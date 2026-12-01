# -*- coding: utf-8 -*-
"""
==============================================================================
 SIMULAÇÃO ELETROTÉRMICA 2D — 1 TRANSISTOR BJT PLANAR NPN (Bloco Base do LM741)
 Disciplina: Materiais e Dispositivos Elétricos — Engenharia Física
 Objetivo:
   1. Representar o corte transversal resultante dos passos de fabricação planar.
   2. Calcular a corrente I_C(V_BE, V_CE, T) pelas equações de MDE.
   3. Mapear onde e por que o calor é gerado (q''' = J · E na junção B-C).
   4. Resolver a difusão térmica 2D em Numba JIT com arquitetura escalável.
==============================================================================
"""
import sys
import io
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from scipy.optimize import brentq
from numba import njit
import warnings
warnings.filterwarnings("ignore")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
else:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")


# =============================================================================
# 1. PARÂMETROS EDITÁVEIS (ALTERE AQUI PARA TESTAR OUTROS CENÁRIOS)
# =============================================================================
CONFIG = {
    # --- Geometria da Lâmina (Corte Transversal 2D + profundidade W_z) ---
    "dom_width_um": 80.0,       # Largura total do recorte da lâmina [µm]
    "dom_height_um": 30.0,      # Espessura simulada (substrato até topo) [µm]
    "dx_um": 1.0,               # Resolução espacial Δx = Δy [µm]
    "emitter_depth_um": 20.0,   # Profundidade (largura Z) do emissor [µm]

    # --- Dopagens das Regiões (Concentrações de Impurezas) ---
    "Na_sub_cm3": 1.0e15,       # Substrato tipo-p [cm⁻³]
    "Nd_epi_cm3": 1.0e16,       # Coletor epitaxial n⁻ (região mais sensível) [cm⁻³]
    "Na_base_cm3": 5.0e17,      # Base tipo-p [cm⁻³]
    "Nd_emit_cm3": 5.0e19,      # Emissor n⁺ [cm⁻³]

    # --- Parâmetros Elétricos do BJT (Região Ativa Direta) ---
    "Is_300_A": 1.0e-14,        # Corrente de saturação reversa a 300 K [A]
    "beta_300": 150.0,          # Ganho de corrente DC (β = I_C / I_B) a 300 K
    "V_early_V": 80.0,          # Tensão de Early V_A [V]
    "R_e_ohm": 40.0,            # Resistência série de emissor/contato (estabilização) [Ω]
    "T_amb_K": 300.0,           # Temperatura da base da lâmina (heat sink) [K]
    "T_jmax_op_C": 150.0,       # Limite operacional clássico de junção em CIs [°C]

    # --- Cenários de Polarização (Tensões aplicadas nos terminais) ---
    # Cada tupla: (Nome do Cenário, V_in_base [V], V_CE [V])
    "scenarios": [
        ("Operação Nominal (LM741)", 0.74, 10.0),
        ("Alta Carga Analógica",     1.20, 15.0),
        ("Sobrecarga / Falha",       1.85, 22.0),
    ],

    # --- Controle Numérico do Solver ---
    "max_coupling_iters": 40,   # Máximo de iterações eletrotérmicas
    "fdm_steps_per_iter": 500,  # Passos FDM por iteração (~0.45 µs físicos)
    "conv_tol_K": 1.0e-3,       # Tolerância de convergência ΔT [K]
}


# =============================================================================
# 2. CONSTANTES FÍSICAS E EQUAÇÕES DE MDE (Silício Monocristalino)
# =============================================================================
Q_E     = 1.602176634e-19   # Carga elementar [C]
K_B_J   = 1.380649e-23      # Constante de Boltzmann [J/K]
K_B_EV  = 8.617333262e-5    # Constante de Boltzmann [eV/K]
HBAR    = 1.054571817e-34   # Constante reduzida de Planck [J·s]
M_0     = 9.1093837e-31     # Massa de repouso do elétron [kg]

M_C_EFF = 1.08 * M_0        # Massa efetiva de estados (condução) [kg]
M_V_EFF = 0.56 * M_0        # Massa efetiva de estados (valência) [kg]

EG0_SI  = 1.1695            # Bandgap do Si a 0 K [eV]
ALPHA_V = 4.73e-4           # Coeficiente α de Varshni [eV/K]
BETA_V  = 636.0             # Temperatura β de Varshni [K]
MU_N_300 = 1417.0           # Mobilidade de elétrons a 300 K [cm²/(V·s)]
GAMMA_N  = 2.42             # Expoente de espalhamento por fônons (Jacoboni-Canali)

# Propriedades térmicas dos materiais (0 = Si, 1 = SiO2, 2 = Alumínio)
RHO_MAT = np.array([2329.0, 2200.0, 2700.0], dtype=np.float64)
CP_MAT  = np.array([700.0,  730.0,  900.0],  dtype=np.float64)
K_MAT_300 = np.array([148.0, 1.4,   237.0],  dtype=np.float64)


def eg_si(T):
    """Encolhimento do bandgap (Equação de Varshni): Eg(T) [eV]."""
    T_s = np.maximum(T, 1.0)
    return EG0_SI - ALPHA_V * T_s**2 / (T_s + BETA_V)


def nc_nv_si(T):
    """Densidades efetivas de estados Nc(T) e Nv(T) [cm⁻³]."""
    T_s = np.maximum(T, 1.0)
    pref = 2.0 * ((K_B_J * T_s) / (2.0 * np.pi * HBAR**2))**1.5 * 1.0e-6
    return pref * (M_C_EFF**1.5), pref * (M_V_EFF**1.5)


def ni_si(T):
    """Concentração intrínseca de portadores ni(T) [cm⁻³]."""
    T_s = np.maximum(T, 1.0)
    Nc, Nv = nc_nv_si(T_s)
    return np.sqrt(Nc * Nv) * np.exp(-eg_si(T_s) / (2.0 * K_B_EV * T_s))


def mu_n_si(T):
    """Mobilidade de elétrons limitada por fônons [cm²/(V·s)]."""
    return MU_N_300 * (np.maximum(T, 1.0) / 300.0)**(-GAMMA_N)


# =============================================================================
# 3. CLASSE REPLICÁVEL DO TRANSISTOR (ESCALÁVEL PARA O LM741)
# =============================================================================
class NPNTransistor:
    """
    Modelo eletrotérmico replicável de 1 BJT Planar NPN.
    Encapsula as equações de MDE + Ebers-Moll para facilitar a instância
    de múltiplos transistores em circuitos maiores (ex.: LM741).
    """
    def __init__(self, name, cfg):
        self.name = name
        self.Is_300 = cfg["Is_300_A"]
        self.beta_300 = cfg["beta_300"]
        self.V_early = cfg["V_early_V"]
        self.R_e = cfg["R_e_ohm"]
        self.Nd_epi = cfg["Nd_epi_cm3"]
        self.Na_base = cfg["Na_base_cm3"]

    def saturation_current(self, T):
        """Is(T) proporcional a T · μ_n(T) · ni(T)²."""
        T_s = max(float(T), 1.0)
        ratio_ni2 = (ni_si(T_s) / ni_si(300.0))**2
        ratio_mu = mu_n_si(T_s) / MU_N_300
        return self.Is_300 * (T_s / 300.0) * ratio_mu * ratio_ni2

    def beta(self, T):
        """Ganho de corrente β(T) cresce levemente com T."""
        return self.beta_300 * (max(float(T), 1.0) / 300.0)**0.7

    def evaluate(self, V_in, V_CE, T, use_re=True):
        """
        Calcula I_C, I_B, I_E (com realimentação da resistência de emissor R_e)
        e as potências separadas por junção:
          - P_EB = I_E · V_BE  (junção Emissor-Base, polarização direta)
          - P_BC = I_C · V_CB  (junção Base-Coletor, campo elétrico intenso)
        """
        T_s = max(float(T), 1.0)
        V_T = K_B_EV * T_s  # Tensão térmica kB·T/q [V]
        Is_T = self.saturation_current(T_s)
        beta_T = self.beta(T_s)
        early_fac = 1.0 + V_CE / self.V_early

        if use_re and self.R_e > 0.0:
            def _f(vbe):
                ic = Is_T * (np.exp(min(vbe / V_T, 45.0)) - 1.0) * early_fac
                ie = ic * (1.0 + 1.0 / beta_T)
                return vbe + ie * self.R_e - V_in
            V_BE = brentq(_f, 0.0, V_in)
        else:
            V_BE = V_in

        I_C = Is_T * (np.exp(min(V_BE / V_T, 45.0)) - 1.0) * early_fac
        I_B = I_C / beta_T
        I_E = I_C + I_B

        V_CB = max(V_CE - V_BE, 0.0)
        P_EB = I_E * V_BE
        P_BC = I_C * V_CB
        P_total = P_EB + P_BC
        return {
            "V_BE": V_BE, "I_C": I_C, "I_B": I_B, "I_E": I_E,
            "P_EB": P_EB, "P_BC": P_BC, "P_total": P_total,
            "Is_T": Is_T, "beta_T": beta_T,
        }

    def intrinsic_breakdown_temp(self):
        """Temperatura onde ni(T) >= Nd_epi (perda de controle da junção B-C)."""
        T_fail_K = brentq(lambda T: float(ni_si(T)) - self.Nd_epi, 350.0, 1500.0)
        return T_fail_K, T_fail_K - 273.15


# =============================================================================
# 4. CONSTRUTOR GEOMÉTRICO DA LÂMINA 2D (RESULTADO DOS 9 PASSOS PLANARES)
# =============================================================================
# Códigos de região para visualização didática:
# 0: Substrato p-Si, 1: Isolação p+, 2: Buried Layer n+, 3: Coletor Epi n-,
# 4: Base p, 5: Emissor n+, 6: Sinker Coletor n+, 7: Óxido SiO2, 8: Metal Al
def place_bjt_on_wafer(region, mat_id, mask_eb, mask_bc, cfg, x_offset_um=0.0):
    """Posiciona 1 BJT Planar NPN na malha 2D a partir de x_offset_um (escalável)."""
    def um_x(val): return int(round((val + x_offset_um) / cfg["dx_um"]))
    def um_y(val): return int(round(val / cfg["dx_um"]))
    ny = region.shape[1]

    y_si_top = um_y(28.0)
    # Isolação p+ nas laterais
    region[um_x(0.0):um_x(15.0), um_y(14.0):y_si_top] = 1
    region[um_x(65.0):um_x(80.0), um_y(14.0):y_si_top] = 1
    # Buried layer n+ (14.0 - 16.5 µm)
    region[um_x(15.0):um_x(65.0), um_y(14.0):um_y(16.5)] = 2
    # Coletor epitaxial n- (16.5 - 28.0 µm)
    region[um_x(15.0):um_x(65.0), um_y(16.5):y_si_top] = 3
    # Sinker n+ do coletor (56 - 62 µm)
    region[um_x(56.0):um_x(62.0), um_y(16.5):y_si_top] = 6
    # Base p (22 - 52 µm, 25.5 - 28.0 µm)
    region[um_x(22.0):um_x(52.0), um_y(25.5):y_si_top] = 4
    # Emissor n+ (28 - 42 µm, 27.0 - 28.0 µm)
    region[um_x(28.0):um_x(42.0), um_y(27.0):y_si_top] = 5

    # Camada isolante SiO2 (28.0 - 29.0 µm)
    y_ox_top = um_y(29.0)
    region[um_x(0.0):um_x(80.0), y_si_top:y_ox_top] = 7
    mat_id[um_x(0.0):um_x(80.0), y_si_top:y_ox_top] = 1

    # Janelas de contato no óxido + Metalização Al (29.0 - 30.0 µm)
    contacts = [
        (um_x(23.0), um_x(26.5)),  # Base (B)
        (um_x(31.0), um_x(39.0)),  # Emissor (E)
        (um_x(57.0), um_x(61.0)),  # Coletor (C)
    ]
    for x0, x1 in contacts:
        region[x0:x1, y_si_top:ny] = 8
        mat_id[x0:x1, y_si_top:ny] = 2

    # Máscaras físicas de geração de calor:
    mask_eb[um_x(28.0):um_x(42.0), um_y(26.5):um_y(27.5)] = 1.0
    mask_bc[um_x(27.0):um_x(43.0), um_y(23.5):um_y(25.5)] = 1.0


def build_bjt_wafer_grid(cfg):
    dx = cfg["dx_um"] * 1.0e-6
    nx = int(round(cfg["dom_width_um"] / cfg["dx_um"]))
    ny = int(round(cfg["dom_height_um"] / cfg["dx_um"]))
    wz = cfg["emitter_depth_um"] * 1.0e-6

    region = np.zeros((nx, ny), dtype=np.int32)
    mat_id = np.zeros((nx, ny), dtype=np.int32)  # 0=Si, 1=SiO2, 2=Al
    mask_eb = np.zeros((nx, ny), dtype=np.float64)
    mask_bc = np.zeros((nx, ny), dtype=np.float64)

    place_bjt_on_wafer(region, mat_id, mask_eb, mask_bc, cfg, x_offset_um=0.0)

    return {
        "nx": nx, "ny": ny, "dx": dx, "wz": wz,
        "region": region, "mat_id": mat_id,
        "mask_eb": mask_eb, "mask_bc": mask_bc,
        "vol_eb": np.sum(mask_eb) * dx * dx * wz,
        "vol_bc": np.sum(mask_bc) * dx * dx * wz,
    }


# =============================================================================
# 5. SOLVER TÉRMICO FDM 2D EM NUMBA JIT (DOUBLE BUFFERING + HETEROGÊNEO)
# =============================================================================
@njit(fastmath=True)
def _k_local(m_id, T_val, k_mat_300):
    """Condutividade térmica dependente de T no Silício; fixa no SiO2 e Al."""
    if m_id == 0:
        return k_mat_300[0] * (300.0 / max(T_val, 200.0))**1.3
    return k_mat_300[m_id]


@njit(fastmath=True)
def _fdm_step_hetero(T_src, T_dst, mat_id, q_vol, rho_mat, cp_mat, k_mat_300, dx, dt, T_amb):
    nx, ny = T_src.shape
    inv_dx2 = 1.0 / (dx * dx)
    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            m = mat_id[i, j]
            Tc = T_src[i, j]
            kc = _k_local(m, Tc, k_mat_300)

            # Média harmônica nas interfaces (essencial para Si/SiO2)
            kr = _k_local(mat_id[i+1, j], T_src[i+1, j], k_mat_300)
            kl = _k_local(mat_id[i-1, j], T_src[i-1, j], k_mat_300)
            ku = _k_local(mat_id[i, j+1], T_src[i, j+1], k_mat_300)
            kd = _k_local(mat_id[i, j-1], T_src[i, j-1], k_mat_300)

            k_e = 2.0 * kc * kr / (kc + kr)
            k_w = 2.0 * kc * kl / (kc + kl)
            k_n = 2.0 * kc * ku / (kc + ku)
            k_s = 2.0 * kc * kd / (kc + kd)

            flux = (k_e * (T_src[i+1, j] - Tc) - k_w * (Tc - T_src[i-1, j]) +
                    k_n * (T_src[i, j+1] - Tc) - k_s * (Tc - T_src[i, j-1])) * inv_dx2

            T_dst[i, j] = Tc + (dt / (rho_mat[m] * cp_mat[m])) * (flux + q_vol[i, j])

    # Condições de contorno:
    # Base (j=0): temperatura fixa T_amb (substrato/dissipador)
    for i in range(nx):
        T_dst[i, 0] = T_amb
        T_dst[i, ny - 1] = T_dst[i, ny - 2]  # Topo adiabático
    # Laterais: adiabáticas (simetria entre transistores vizinhos)
    for j in range(ny):
        T_dst[0, j] = T_dst[1, j]
        T_dst[nx - 1, j] = T_dst[nx - 2, j]


@njit(fastmath=True)
def solve_fdm_numba(T0, T1, mat_id, q_vol, rho_mat, cp_mat, k_mat_300, dx, dt, n_steps, T_amb):
    for _ in range(n_steps // 2):
        _fdm_step_hetero(T0, T1, mat_id, q_vol, rho_mat, cp_mat, k_mat_300, dx, dt, T_amb)
        _fdm_step_hetero(T1, T0, mat_id, q_vol, rho_mat, cp_mat, k_mat_300, dx, dt, T_amb)


# =============================================================================
# 6. EXECUÇÃO DOS CENÁRIOS E VALIDAÇÃO DE CONSERVAÇÃO DE POTÊNCIA
# =============================================================================
def main():
    print("=" * 72)
    print("  SIMULAÇÃO ELETROTÉRMICA 2D — 1 BJT PLANAR NPN (Base do LM741)")
    print("=" * 72)

    grid = build_bjt_wafer_grid(CONFIG)
    bjt = NPNTransistor("Q1_NPN", CONFIG)

    T_fail_K, T_fail_C = bjt.intrinsic_breakdown_temp()
    print(f"  Falha Intrínseca (n_i = N_d,epi = {CONFIG['Nd_epi_cm3']:.1e} cm⁻³): "
          f"{T_fail_K:.1f} K ({T_fail_C:.1f} °C)")
    print(f"  Limite Operacional Padrão de Junção (Tj,max): {CONFIG['T_jmax_op_C']:.1f} °C\n")

    alpha_max = max(K_MAT_300 / (RHO_MAT * CP_MAT))
    dt_fdm = 0.35 * (grid["dx"]**2 / (4.0 * alpha_max))

    T0 = np.full((grid["nx"], grid["ny"]), CONFIG["T_amb_K"], dtype=np.float64)
    T1 = np.full((grid["nx"], grid["ny"]), CONFIG["T_amb_K"], dtype=np.float64)
    q_dummy = np.zeros_like(T0)

    # Warmup Numba JIT
    t_w = time.perf_counter()
    solve_fdm_numba(T0, T1, grid["mat_id"], q_dummy, RHO_MAT, CP_MAT, K_MAT_300,
                    grid["dx"], dt_fdm, 4, CONFIG["T_amb_K"])
    print(f"  Compilação Numba JIT concluída em {time.perf_counter() - t_w:.2f} s\n")

    results = []
    for sc_name, V_in, V_CE in CONFIG["scenarios"]:
        T0.fill(CONFIG["T_amb_K"])
        T1.fill(CONFIG["T_amb_K"])
        T_junc = CONFIG["T_amb_K"]
        hist_T_max = [CONFIG["T_amb_K"] - 273.15]
        hist_t_us = [0.0]

        for it in range(CONFIG["max_coupling_iters"]):
            elec = bjt.evaluate(V_in, V_CE, T_junc)
            q_vol = (elec["P_EB"] / grid["vol_eb"]) * grid["mask_eb"] + \
                    (elec["P_BC"] / grid["vol_bc"]) * grid["mask_bc"]

            # Verificação de conservação de potência (tolerância relativa)
            p_check = np.sum(q_vol) * (grid["dx"]**2 * grid["wz"])
            assert abs(p_check - elec["P_total"]) <= 1e-9 * max(1.0, elec["P_total"]), \
                "Erro na conservação de potência!"

            solve_fdm_numba(T0, T1, grid["mat_id"], q_vol, RHO_MAT, CP_MAT, K_MAT_300,
                            grid["dx"], dt_fdm, CONFIG["fdm_steps_per_iter"], CONFIG["T_amb_K"])

            T_new = float(np.max(T0 * (grid["mask_bc"] > 0)))
            hist_T_max.append(float(np.max(T0)) - 273.15)
            hist_t_us.append((it + 1) * CONFIG["fdm_steps_per_iter"] * dt_fdm * 1e6)

            if T_new >= T_fail_K:
                T_junc = T_new
                break
            if abs(T_new - T_junc) < CONFIG["conv_tol_K"]:
                T_junc = T_new
                break
            T_junc = 0.5 * T_junc + 0.5 * T_new  # Sub-relaxação para estabilidade

        elec_final = bjt.evaluate(V_in, V_CE, T_junc)
        T_max_C = float(np.max(T0)) - 273.15
        results.append({
            "name": sc_name, "V_in": V_in, "V_BE": elec_final["V_BE"], "V_CE": V_CE,
            "I_C_mA": elec_final["I_C"] * 1e3, "P_mW": elec_final["P_total"] * 1e3,
            "P_BC_pct": 100.0 * elec_final["P_BC"] / elec_final["P_total"],
            "T_max_C": T_max_C, "T_field": T0.copy(),
            "hist_t_us": hist_t_us, "hist_T_max": hist_T_max,
        })
        print(f"  [{sc_name}] V_in={V_in:.2f} V (V_BE={elec_final['V_BE']:.3f} V), V_CE={V_CE:.1f} V -> "
              f"I_C={elec_final['I_C']*1e3:.2f} mA | P={elec_final['P_total']*1e3:.1f} mW "
              f"({100*elec_final['P_BC']/elec_final['P_total']:.1f}% na junção B-C) | "
              f"T_máx={T_max_C:.1f} °C")

    # =========================================================================
    # 7. PAINEL VISUAL (CORTE 9 PASSOS + MAPA DE CALOR + CURVAS ELÉTRICAS/FALHA)
    # =========================================================================
    plt.rcParams.update({"font.family": "serif", "font.size": 9.0})
    fig = plt.figure(figsize=(15.0, 9.2), dpi=300)
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.15, 1.0], hspace=0.35, wspace=0.25)

    extent_um = [0, CONFIG["dom_width_um"], 0, CONFIG["dom_height_um"]]

    # --- (a) Corte Transversal da Lâmina (Resultado dos 9 Passos) ---
    ax0 = fig.add_subplot(gs[0, 0])
    cmap_reg = plt.cm.colors.ListedColormap([
        "#D9D9D9", "#A6A6A6", "#F4A261", "#90BE6D", "#4D908E", "#E76F51", "#F9C74F", "#A8DADC", "#264653"
    ])
    ax0.imshow(grid["region"].T, origin="lower", extent=extent_um, cmap=cmap_reg, aspect="auto", interpolation="nearest")
    ax0.set_title("(a) Corte Transversal da Lâmina (Resultado dos Passos Planares)", fontweight="bold")
    ax0.set_xlabel("Posição Lateral x [µm]")
    ax0.set_ylabel("Altura y [µm]")
    labels_reg = [
        (0, "Substrato p (Passo 1)"), (1, "Isolação p+ (Passos 3-4)"),
        (2, "Buried Layer n+"), (3, "Coletor Epi n-"),
        (4, "Base p (Passo 5)"), (5, "Emissor n+ (Passo 7)"),
        (6, "Sinker Coletor n+"), (7, "Óxido SiO₂ (Passos 1,8)"),
        (8, "Contatos Al B,E,C (Passo 9)")
    ]
    patches = [mpatches.Patch(color=cmap_reg(idx), label=lbl) for idx, lbl in labels_reg]
    ax0.legend(handles=patches, loc="lower left", fontsize=6.6, ncol=2, framealpha=0.92)

    # --- (b) Mapa de Calor 2D (Cenário de Sobrecarga) ---
    ax1 = fig.add_subplot(gs[0, 1])
    stress = results[-1]
    im = ax1.imshow((stress["T_field"] - 273.15).T, origin="lower", extent=extent_um,
                    cmap="inferno", aspect="auto", interpolation="bilinear")
    plt.colorbar(im, ax=ax1, label="Temperatura [°C]")
    ax1.axhline(28.0, color="white", linestyle="--", linewidth=0.8, alpha=0.8)
    ax1.text(2.0, 28.4, "Interface Si / SiO₂ (Barreira Térmica)", color="white", fontsize=7.5)
    rect_bc = mpatches.Rectangle((27.0, 23.5), 16.0, 2.0, fill=False, edgecolor="cyan",
                                 linestyle="--", linewidth=1.2)
    ax1.add_patch(rect_bc)
    ax1.text(27.0, 21.6, "Junção B–C (Pico J·E)", color="cyan", fontsize=7.5, fontweight="bold")
    ax1.set_title(f"(b) Mapa de Calor 2D — {stress['name']} ($T_{{máx}}={stress['T_max_C']:.1f}\\,^\\circ$C)", fontweight="bold")
    ax1.set_xlabel("Posição Lateral x [µm]")
    ax1.set_ylabel("Altura y [µm]")

    # --- (c) Curvas I_C x V_CE em Diferentes Temperaturas (MDE) ---
    ax2 = fig.add_subplot(gs[1, 0])
    Vce_arr = np.linspace(0.0, 24.0, 120)
    Vbe_ref = 0.68
    for T_k, ls in [(300, "-"), (373, "--"), (423, "-."), (473, ":")]:
        Ic_arr = [bjt.evaluate(Vbe_ref, v, T_k, use_re=False)["I_C"] * 1e3 for v in Vce_arr]
        ax2.plot(Vce_arr, Ic_arr, linestyle=ls, linewidth=1.6,
                 label=f"T = {T_k} K ({T_k-273.15:.0f} °C)")
    ax2.set_title(f"(c) Efeito da Temperatura em $I_C \\times V_{{CE}}$ ($V_{{BE}} = {Vbe_ref}\\,$V fixo)", fontweight="bold")
    ax2.set_xlabel("Tensão Coletor–Emissor $V_{CE}$ [V]")
    ax2.set_ylabel("Corrente de Coletor $I_C$ [mA]")
    ax2.set_yscale("log")
    ax2.grid(True, which="both", linestyle=":", alpha=0.6)
    ax2.legend(fontsize=8.0)

    # --- (d) Evolução Térmica + Resumo dos Cenários e Limite de Falha ---
    ax3 = fig.add_subplot(gs[1, 1])
    for res in results:
        ax3.plot(res["hist_t_us"], res["hist_T_max"], linewidth=1.8,
                 label=f"{res['name']} ($V_{{CE}}={res['V_CE']}\\,$V, $P={res['P_mW']:.0f}\\,$mW)")
    ax3.axhline(CONFIG["T_jmax_op_C"], color="#D62828", linestyle="--", linewidth=1.3,
                label=f"Limite Operacional $T_{{j,\\max}}={CONFIG['T_jmax_op_C']:.0f}\\,^\\circ$C")
    ax3.axhline(T_fail_C, color="#000000", linestyle=":", linewidth=1.3,
                label=f"Colapso Intrínseco ($n_i = N_{{d,epi}}$): {T_fail_C:.0f} °C")
    ax3.set_title("(d) Aquecimento da Junção vs. Limites de Falha do Silício", fontweight="bold")
    ax3.set_xlabel("Tempo Físico Simulado [µs]")
    ax3.set_ylabel("Temperatura Máxima na Junção B–C [°C]")
    ax3.grid(True, linestyle=":", alpha=0.6)
    ax3.legend(fontsize=7.3, loc="upper left")

    fig.suptitle("Simulação Eletrotérmica 2D de 1 Transistor BJT Planar NPN (MDE + Numba FDM)",
                 fontsize=12.5, fontweight="bold", y=0.98)
    plt.savefig("transistor_resultado.png", dpi=300, bbox_inches="tight")
    print("\n  Figura salva em: transistor_resultado.png")


if __name__ == "__main__":
    main()
