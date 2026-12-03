# -*- coding: utf-8 -*-
"""
==============================================================================
 SIMULAÇÃO ELETROTÉRMICA 2D — 1 TRANSISTOR BJT PLANAR NPN (Bloco Base do LM741)
 Disciplina: Materiais e Dispositivos Elétricos — Engenharia Física
 Objetivo:
   1. Representar o corte transversal real do BJT planar integrado (Gray & Meyer /
      Camenzind), com Base p passando por baixo do Emissor n+ e terminais E-B-C.
   2. Calcular I_C, I_B, I_E e P_EB / P_BC pelas equações de MDE + Ebers-Moll.
   3. Mapear onde e por que o calor é gerado (q''' = J · E na junção B-C).
   4. Resolver a difusão térmica 2D em Numba JIT com fronteira superior física
      (Lei de Resfriamento de Newton) e geometria 100% parametrizada em CONFIG.
==============================================================================
"""
import sys
import io
import os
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
# 1. PARÂMETROS EDITÁVEIS (ALTERE AQUI PARA TESTAR OUTROS TAMANHOS E CENÁRIOS)
#    Todas as regiões, contatos E-B-C e o retângulo do hotspot se ajustam
#    automaticamente a partir destas larguras e espessuras.
# =============================================================================
CONFIG = {
    # --- Geometria Parametrizada do Corte Planar Vertical [µm] ---
    "dx_um": 0.5,                  # Resolução espacial Δx = Δy [µm]
    "emitter_depth_um": 20.0,      # Profundidade do transistor no eixo Z [µm]
    "ref_emitter_area_um2": 280.0, # Área base de referência (14 µm × 20 µm)

    # Larguras horizontais (da esquerda para a direita) [µm]
    "isolation_width_um": 12.0,    # Parede de isolação p+ em cada lado [µm]
    "epi_margin_um": 4.0,          # Folga de coletor epi n- até a isolação [µm]
    "base_left_rim_um": 2.0,       # Borda esquerda da Base p envolvendo o Emissor [µm]
    "emitter_width_um": 14.0,      # Largura do Emissor n+ (dentro da Base p) [µm]
    "base_contact_zone_um": 14.0,  # Zona exposta da Base p à direita do Emissor [µm]
    "bc_gap_um": 4.0,              # Espaço epi n- entre Base p e Sinker n+ [µm]
    "sinker_width_um": 8.0,        # Largura do Sinker n+ do Coletor [µm]

    # Alturas / espessuras verticais (de baixo para cima) [µm]
    "sub_height_um": 14.0,         # Substrato p inferior [µm]
    "buried_thickness_um": 2.5,    # Buried Layer n+ [µm]
    "epi_thickness_um": 9.5,       # Coletor epitaxial n- [µm]
    "base_depth_um": 3.0,          # Profundidade total da Base p (passa sob E) [µm]
    "emitter_depth_y_um": 1.5,     # Profundidade do Emissor n+ dentro da Base [µm]
    "oxide_thickness_um": 2.0,     # Espessura do óxido isolante SiO2 [µm]
    "metal_thickness_um": 2.0,     # Altura dos contatos metálicos Al acima do SiO2 [µm]
    "contact_width_um": 5.0,       # Largura metálica de cada contato (E, B, C) [µm]

    # --- Dopagens das Regiões (Concentrações de Impurezas) ---
    "Na_sub_cm3": 1.0e15,          # Substrato tipo-p [cm⁻³]
    "Nd_epi_cm3": 1.0e16,          # Coletor epitaxial n⁻ (região mais sensível) [cm⁻³]
    "Na_base_cm3": 5.0e17,         # Base tipo-p [cm⁻³]
    "Nd_emit_cm3": 5.0e19,         # Emissor n⁺ [cm⁻³]

    # --- Parâmetros Elétricos do BJT (Região Ativa Direta) ---
    "Is_300_A": 1.0e-14,           # Corrente de saturação reversa a 300 K [A]
    "beta_300": 150.0,             # Ganho de corrente DC (β = I_C / I_B) a 300 K
    "V_early_V": 80.0,             # Tensão de Early V_A [V]
    "R_e_ohm": 40.0,               # Resistência série de emissor (estabilização) [Ω]
    "T_amb_K": 300.0,              # Temperatura da base da lâmina (heat sink) [K]
    "T_jmax_op_C": 150.0,          # Limite operacional clássico de junção em CIs [°C]

    # --- Condição de Contorno Térmica Superior (Lei de Resfriamento de Newton) ---
    # -k ∂T/∂y = h_top · (T_topo - T_amb). Use 0.0 para topo adiabático.
    "h_top_W_m2K": 2.0e6,          # Condutância térmica efetiva no topo [W/(m²·K)]

    # --- Cenários de Polarização (Tensões aplicadas nos terminais) ---
    # Cada tupla: (Nome do Cenário, V_in_base [V], V_CE [V])
    "scenarios": [
        ("Operação Nominal (LM741)", 0.74, 10.0),
        ("Alta Carga Analógica",     1.20, 15.0),
        ("Sobrecarga / Falha",       1.85, 22.0),
    ],

    # --- Controle Numérico do Solver ---
    "max_coupling_iters": 40,      # Máximo de iterações eletrotérmicas
    "fdm_steps_per_iter": 2000,    # Passos FDM por iteração (~0.9 µs físicos)
    "conv_tol_K": 1.0e-3,          # Tolerância de convergência ΔT [K]
}


# =============================================================================
# 2. CONSTANTES FÍSICAS E EQUAÇÕES DE MDE (Silício Monocristalino)
# =============================================================================
Q_E      = 1.602176634e-19  # Carga elementar [C]
K_B_J    = 1.380649e-23     # Constante de Boltzmann [J/K]
K_B_EV   = 8.617333262e-5   # Constante de Boltzmann [eV/K]
HBAR     = 1.054571817e-34  # Constante reduzida de Planck [J·s]
M_0      = 9.1093837e-31    # Massa de repouso do elétron [kg]

M_C_EFF  = 1.08 * M_0       # Massa efetiva de estados (condução) [kg]
M_V_EFF  = 0.56 * M_0       # Massa efetiva de estados (valência) [kg]

EG0_SI   = 1.1695           # Bandgap do Si a 0 K [eV]
ALPHA_V  = 4.73e-4          # Coeficiente α de Varshni [eV/K]
BETA_V   = 636.0            # Temperatura β de Varshni [K]
MU_N_300 = 1417.0           # Mobilidade de elétrons a 300 K [cm²/(V·s)]
GAMMA_N  = 2.42             # Expoente de espalhamento por fônons (Jacoboni-Canali)

# Propriedades térmicas dos materiais (0 = Si, 1 = SiO2, 2 = Alumínio)
RHO_MAT   = np.array([2329.0, 2200.0, 2700.0], dtype=np.float64)
CP_MAT    = np.array([700.0,  730.0,  900.0],  dtype=np.float64)
K_MAT_300 = np.array([148.0,  1.4,    237.0],  dtype=np.float64)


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
# 3. CLASSE REPLICÁVEL DO TRANSISTOR (MDE + EBERS-MOLL)
# =============================================================================
class NPNTransistor:
    """
    Modelo eletrotérmico replicável de 1 BJT Planar NPN.
    Encapsula as equações de MDE + Ebers-Moll para o dispositivo ativo.
    """
    def __init__(self, name, cfg):
        self.name = name
        area_scale = (cfg["emitter_width_um"] * cfg["emitter_depth_um"]) / cfg["ref_emitter_area_um2"]
        self.Is_300 = cfg["Is_300_A"] * area_scale
        self.beta_300 = cfg["beta_300"]
        self.V_early = cfg["V_early_V"]
        self.R_e = cfg["R_e_ohm"] / area_scale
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
        V_T = K_B_EV * T_s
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
# 4. CONSTRUTOR GEOMÉTRICO PARAMETRIZADO DO BJT PLANAR VERTICAL REAL
# =============================================================================
# Códigos de região:
# 0: Substrato p | 1: Isolação p+ | 2: Buried Layer n+ | 3: Coletor Epi n-
# 4: Base p (passa sob Emissor) | 5: Emissor n+ | 6: Sinker Coletor n+
# 7: Óxido SiO2 | 8: Contatos Al (E, B, C)
def get_domain_dims(cfg):
    """Calcula largura e altura totais do domínio automaticamente a partir de CONFIG."""
    dom_w = (2.0 * cfg["isolation_width_um"]
             + 2.0 * cfg["epi_margin_um"]
             + cfg["base_left_rim_um"]
             + cfg["emitter_width_um"]
             + cfg["base_contact_zone_um"]
             + cfg["bc_gap_um"]
             + cfg["sinker_width_um"])
    dom_h = (cfg["sub_height_um"]
             + cfg["buried_thickness_um"]
             + cfg["epi_thickness_um"]
             + cfg["oxide_thickness_um"]
             + cfg["metal_thickness_um"])
    return dom_w, dom_h


def mask_bbox_um(mask, dx_um):
    """Retorna (x0, y0, largura, altura) em µm direto dos índices ativos da máscara."""
    ix, iy = np.where(mask > 0.0)
    x0 = float(ix.min()) * dx_um
    y0 = float(iy.min()) * dx_um
    w = float(ix.max() - ix.min() + 1) * dx_um
    h = float(iy.max() - iy.min() + 1) * dx_um
    return x0, y0, w, h


def place_bjt_on_wafer(region, mat_id, mask_eb, mask_bc, cfg, x_offset_um=0.0):
    """
    Posiciona 1 BJT Planar NPN real na malha 2D usando apenas parâmetros de CONFIG:
      - Base p envolve e passa por baixo do Emissor n+ (canal vertical N+/P/N-).
      - Emissor n+ no lado esquerdo da Base; contato da Base no meio; Sinker C à direita.
      - Contatos metálicos no topo na sequência E — B — C.
    """
    dx_um = cfg["dx_um"]
    def um_x(val): return int(round((val + x_offset_um) / dx_um))
    def um_y(val): return int(round(val / dx_um))
    ny = region.shape[1]

    # Coordenadas horizontais parametrizadas
    x_isl_l = cfg["isolation_width_um"]
    x_base0 = x_isl_l + cfg["epi_margin_um"]
    x_emit0 = x_base0 + cfg["base_left_rim_um"]
    x_emit1 = x_emit0 + cfg["emitter_width_um"]
    x_base1 = x_emit1 + cfg["base_contact_zone_um"]
    x_sink0 = x_base1 + cfg["bc_gap_um"]
    x_sink1 = x_sink0 + cfg["sinker_width_um"]
    x_isl_r = x_sink1 + cfg["epi_margin_um"]
    x_end   = x_isl_r + cfg["isolation_width_um"]

    # Coordenadas verticais parametrizadas
    y_sub      = cfg["sub_height_um"]
    y_bur_top  = y_sub + cfg["buried_thickness_um"]
    y_si_top   = y_bur_top + cfg["epi_thickness_um"]
    y_base_bot = max(y_bur_top + dx_um, y_si_top - cfg["base_depth_um"])
    y_emit_bot = max(y_base_bot + dx_um, y_si_top - cfg["emitter_depth_y_um"])

    # 1. Isolação p+ nas duas laterais (vai até o substrato p)
    region[um_x(0.0):um_x(x_isl_l), um_y(y_sub):um_y(y_si_top)] = 1
    region[um_x(x_isl_r):um_x(x_end), um_y(y_sub):um_y(y_si_top)] = 1

    # 2. Buried layer n+ (sob toda a ilha do coletor)
    region[um_x(x_isl_l):um_x(x_isl_r), um_y(y_sub):um_y(y_bur_top)] = 2

    # 3. Coletor epitaxial n-
    region[um_x(x_isl_l):um_x(x_isl_r), um_y(y_bur_top):um_y(y_si_top)] = 3

    # 4. Sinker n+ do coletor (liga a superfície até a buried layer)
    region[um_x(x_sink0):um_x(x_sink1), um_y(y_bur_top):um_y(y_si_top)] = 6

    # 5. Base p (envolve e passa POR BAIXO de todo o Emissor n+)
    region[um_x(x_base0):um_x(x_base1), um_y(y_base_bot):um_y(y_si_top)] = 4

    # 6. Emissor n+ (lado esquerdo dentro do poço da Base p)
    region[um_x(x_emit0):um_x(x_emit1), um_y(y_emit_bot):um_y(y_si_top)] = 5

    # 7. Camada isolante de Óxido SiO2 (cobre de y_si_top até o topo, aberta nos contatos)
    region[um_x(0.0):um_x(x_end), um_y(y_si_top):ny] = 7
    mat_id[um_x(0.0):um_x(x_end), um_y(y_si_top):ny] = 1

    # 8. Contatos Al na ordem E — B (meio) — C
    cw_e = min(cfg["contact_width_um"], 0.65 * cfg["emitter_width_um"])
    cw_b = min(cfg["contact_width_um"], 0.65 * cfg["base_contact_zone_um"])
    cw_c = min(cfg["contact_width_um"], 0.70 * cfg["sinker_width_um"])

    xc_e = 0.5 * (x_emit0 + x_emit1)
    xc_b = 0.5 * (x_emit1 + x_base1)
    xc_c = 0.5 * (x_sink0 + x_sink1)

    contacts_meta = [
        ("E", xc_e, xc_e - 0.5 * cw_e, xc_e + 0.5 * cw_e),
        ("B", xc_b, xc_b - 0.5 * cw_b, xc_b + 0.5 * cw_b),
        ("C", xc_c, xc_c - 0.5 * cw_c, xc_c + 0.5 * cw_c),
    ]
    for _, _, c0, c1 in contacts_meta:
        region[um_x(c0):um_x(c1), um_y(y_si_top):ny] = 8
        mat_id[um_x(c0):um_x(c1), um_y(y_si_top):ny] = 2

    # 9. Máscaras físicas de geração de calor nas junções sob o caminho de corrente:
    #    - E–B: interface Emissor n+ / Base p
    #    - B–C: depleção Base p / Coletor Epi n- logo abaixo do Emissor (pico J·E)
    iy_eb = um_y(y_emit_bot)
    h_eb = max(1, int(round(1.0 / dx_um)))
    mask_eb[um_x(x_emit0):um_x(x_emit1), iy_eb - h_eb // 2 : iy_eb - h_eb // 2 + h_eb] = 1.0
    bc_pad = 1.0
    mask_bc[um_x(x_emit0 - bc_pad):um_x(x_emit1 + bc_pad),
            um_y(y_base_bot - 2.0):um_y(y_base_bot)] = 1.0

    return {
        "contacts": contacts_meta,
        "y_si_top": y_si_top,
        "y_base_bot": y_base_bot,
    }


def build_bjt_wafer_grid(cfg):
    dom_w, dom_h = get_domain_dims(cfg)
    dx = cfg["dx_um"] * 1.0e-6
    nx = int(round(dom_w / cfg["dx_um"]))
    ny = int(round(dom_h / cfg["dx_um"]))
    wz = cfg["emitter_depth_um"] * 1.0e-6

    region = np.zeros((nx, ny), dtype=np.int32)
    mat_id = np.zeros((nx, ny), dtype=np.int32)  # 0=Si, 1=SiO2, 2=Al
    mask_eb = np.zeros((nx, ny), dtype=np.float64)
    mask_bc = np.zeros((nx, ny), dtype=np.float64)

    geom_meta = place_bjt_on_wafer(region, mat_id, mask_eb, mask_bc, cfg, x_offset_um=0.0)

    return {
        "nx": nx, "ny": ny, "dx": dx, "dx_um": cfg["dx_um"], "wz": wz,
        "dom_w_um": dom_w, "dom_h_um": dom_h,
        "region": region, "mat_id": mat_id,
        "mask_eb": mask_eb, "mask_bc": mask_bc,
        "vol_eb": np.sum(mask_eb) * dx * dx * wz,
        "vol_bc": np.sum(mask_bc) * dx * dx * wz,
        "meta": geom_meta,
    }


# =============================================================================
# 5. SOLVER TÉRMICO FDM 2D EM NUMBA JIT (COM CONTORNO ROBIN NO TOPO)
# =============================================================================
@njit(fastmath=True, cache=True)
def _update_k_grid(T_src, mat_id, k_grid, k_mat_300):
    """Atualiza k(T) na malha: k_Si(T) ∝ T^(-1,3); SiO2 e Al fixos."""
    nx, ny = T_src.shape
    k_si_300 = k_mat_300[0]
    for i in range(nx):
        for j in range(ny):
            m = mat_id[i, j]
            if m == 0:
                Tc = T_src[i, j]
                if Tc < 200.0:
                    Tc = 200.0
                k_grid[i, j] = k_si_300 * (300.0 / Tc) ** 1.3
            else:
                k_grid[i, j] = k_mat_300[m]


@njit(fastmath=True, cache=True)
def _fdm_step_hetero(T_src, T_dst, mat_id, k_grid, q_vol, rho_cp_inv,
                     dx, dt, T_amb, h_top):
    nx, ny = T_src.shape
    inv_dx2 = 1.0 / (dx * dx)

    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            m = mat_id[i, j]
            Tc = T_src[i, j]
            kc = k_grid[i, j]
            kr = k_grid[i + 1, j]
            kl = k_grid[i - 1, j]
            ku = k_grid[i, j + 1]
            kd = k_grid[i, j - 1]

            # Média harmônica nas interfaces (crítica na transição Si / SiO2)
            k_e = 2.0 * kc * kr / (kc + kr)
            k_w = 2.0 * kc * kl / (kc + kl)
            k_n = 2.0 * kc * ku / (kc + ku)
            k_s = 2.0 * kc * kd / (kc + kd)

            flux = (k_e * (T_src[i + 1, j] - Tc) - k_w * (Tc - T_src[i - 1, j]) +
                    k_n * (T_src[i, j + 1] - Tc) - k_s * (Tc - T_src[i, j - 1])) * inv_dx2

            T_dst[i, j] = Tc + (dt * rho_cp_inv[m]) * (flux + q_vol[i, j])

    # Base (j=0): temperatura fixa T_amb (substrato/dissipador)
    for i in range(nx):
        T_dst[i, 0] = T_amb

    # Topo (j=ny-1): Lei de Resfriamento de Newton (-k ∂T/∂y = h_top (T - T_amb))
    if h_top <= 0.0:
        for i in range(1, nx - 1):
            T_dst[i, ny - 1] = T_dst[i, ny - 2]
    else:
        j = ny - 1
        for i in range(1, nx - 1):
            m = mat_id[i, j]
            Tc = T_src[i, j]
            kc = k_grid[i, j]
            kr = k_grid[i + 1, j]
            kl = k_grid[i - 1, j]
            kd = k_grid[i, j - 1]

            k_e = 2.0 * kc * kr / (kc + kr)
            k_w = 2.0 * kc * kl / (kc + kl)
            k_s = 2.0 * kc * kd / (kc + kd)

            flux_lat = (k_e * (T_src[i + 1, j] - Tc) - k_w * (Tc - T_src[i - 1, j])) * inv_dx2
            flux_bot = -k_s * (Tc - T_src[i, j - 1]) * inv_dx2
            loss_top = -h_top * (Tc - T_amb) / dx

            T_dst[i, j] = Tc + (dt * rho_cp_inv[m]) * (
                flux_lat + flux_bot + loss_top + q_vol[i, j]
            )

    # Laterais: adiabáticas (simetria entre transistores vizinhos)
    for j in range(ny):
        T_dst[0, j] = T_dst[1, j]
        T_dst[nx - 1, j] = T_dst[nx - 2, j]


@njit(fastmath=True, cache=True)
def solve_fdm_numba(T0, T1, mat_id, q_vol, rho_mat, cp_mat, k_mat_300,
                    dx, dt, n_steps, T_amb, h_top):
    nx, ny = T0.shape
    k_grid = np.empty((nx, ny), dtype=np.float64)
    rho_cp_inv = 1.0 / (rho_mat * cp_mat)
    for step in range(n_steps // 2):
        if step % 10 == 0:
            _update_k_grid(T0, mat_id, k_grid, k_mat_300)
        _fdm_step_hetero(T0, T1, mat_id, k_grid, q_vol, rho_cp_inv,
                         dx, dt, T_amb, h_top)
        _fdm_step_hetero(T1, T0, mat_id, k_grid, q_vol, rho_cp_inv,
                         dx, dt, T_amb, h_top)


def compute_stable_dt(dx, h_top):
    """Passo temporal máximo estável considerando difusão interna + perda h_top."""
    rate_int = max(4.0 * K_MAT_300 / (RHO_MAT * CP_MAT * dx * dx))
    rate_top = max((3.0 * K_MAT_300 + max(h_top, 0.0) * dx) / (RHO_MAT * CP_MAT * dx * dx))
    return 0.70 / max(rate_int, rate_top)


def _save_fig_safe(fig, filename, dpi=300):
    """Salva figura via buffer em disco para evitar conflito de bloqueio w+b no Windows."""
    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(out_dir, filename)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    with open(out_path, "wb") as f:
        f.write(buf.getvalue())


# =============================================================================
# 6. EXECUÇÃO E PAINEL VISUAL 2x2
# =============================================================================
def run_simulation(cfg, output_filename="transistor_resultado.png"):
    """Roda a simulação completa para um dado CONFIG e gera a figura 2x2."""
    print("=" * 72)
    print("  SIMULAÇÃO ELETROTÉRMICA 2D — 1 BJT PLANAR NPN (Base do LM741)")
    print("=" * 72)

    grid = build_bjt_wafer_grid(cfg)
    bjt = NPNTransistor("Q1_NPN", cfg)

    T_fail_K, T_fail_C = bjt.intrinsic_breakdown_temp()
    print(f"  Domínio: {grid['dom_w_um']:.1f} × {grid['dom_h_um']:.1f} µm "
          f"(Emissor={cfg['emitter_width_um']:.1f} µm, Base={cfg['base_contact_zone_um']:.1f} µm)")
    print(f"  Falha Intrínseca (n_i = N_d,epi = {cfg['Nd_epi_cm3']:.1e} cm⁻³): "
          f"{T_fail_K:.1f} K ({T_fail_C:.1f} °C)")
    print(f"  Limite Operacional Padrão de Junção (Tj,max): {cfg['T_jmax_op_C']:.1f} °C\n")

    dt_fdm = compute_stable_dt(grid["dx"], cfg["h_top_W_m2K"])
    T0 = np.full((grid["nx"], grid["ny"]), cfg["T_amb_K"], dtype=np.float64)
    T1 = np.full((grid["nx"], grid["ny"]), cfg["T_amb_K"], dtype=np.float64)
    q_dummy = np.zeros_like(T0)

    t_w = time.perf_counter()
    solve_fdm_numba(T0, T1, grid["mat_id"], q_dummy, RHO_MAT, CP_MAT, K_MAT_300,
                    grid["dx"], dt_fdm, 4, cfg["T_amb_K"], cfg["h_top_W_m2K"])
    print(f"  Compilação Numba JIT concluída em {time.perf_counter() - t_w:.2f} s\n")

    results = []
    for sc_name, V_in, V_CE in cfg["scenarios"]:
        T0.fill(cfg["T_amb_K"])
        T1.fill(cfg["T_amb_K"])
        T_junc = cfg["T_amb_K"]
        hist_T_max = [cfg["T_amb_K"] - 273.15]
        hist_t_us = [0.0]

        for it in range(cfg["max_coupling_iters"]):
            elec = bjt.evaluate(V_in, V_CE, T_junc)
            q_vol = (elec["P_EB"] / grid["vol_eb"]) * grid["mask_eb"] + \
                    (elec["P_BC"] / grid["vol_bc"]) * grid["mask_bc"]

            p_check = np.sum(q_vol) * (grid["dx"]**2 * grid["wz"])
            assert abs(p_check - elec["P_total"]) <= 1e-9 * max(1.0, elec["P_total"]), \
                "Erro na conservação de potência!"

            solve_fdm_numba(T0, T1, grid["mat_id"], q_vol, RHO_MAT, CP_MAT, K_MAT_300,
                            grid["dx"], dt_fdm, cfg["fdm_steps_per_iter"],
                            cfg["T_amb_K"], cfg["h_top_W_m2K"])

            T_new = float(np.max(T0 * (grid["mask_bc"] > 0)))
            hist_T_max.append(float(np.max(T0)) - 273.15)
            hist_t_us.append((it + 1) * cfg["fdm_steps_per_iter"] * dt_fdm * 1e6)

            if T_new >= T_fail_K or abs(T_new - T_junc) < cfg["conv_tol_K"]:
                T_junc = T_new
                break
            T_junc = 0.5 * T_junc + 0.5 * T_new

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
    # 7. PAINEL VISUAL 2x2
    # =========================================================================
    plt.rcParams.update({"font.family": "serif", "font.size": 9.0})
    fig = plt.figure(figsize=(15.0, 9.2), dpi=300)
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.15, 1.0], hspace=0.35, wspace=0.25)

    extent_um = [0.0, grid["dom_w_um"], 0.0, grid["dom_h_um"]]
    meta = grid["meta"]

    # --- (a) Corte Transversal da Lâmina (Sem passos na legenda; contatos E-B-C) ---
    ax0 = fig.add_subplot(gs[0, 0])
    cmap_reg = plt.cm.colors.ListedColormap([
        "#D9D9D9", "#A6A6A6", "#F4A261", "#90BE6D", "#4D908E", "#E76F51", "#F9C74F", "#A8DADC", "#264653"
    ])
    ax0.imshow(grid["region"].T, origin="lower", extent=extent_um,
               cmap=cmap_reg, aspect="auto", interpolation="nearest", vmin=0, vmax=8)
    ax0.set_title("(a) Corte Transversal do Transistor Planar NPN (Contatos E — B — C)",
                  fontweight="bold")
    ax0.set_xlabel("Posição Lateral x [µm]")
    ax0.set_ylabel("Altura y [µm]")

    y_pin = grid["dom_h_um"] - 0.5 * (cfg["oxide_thickness_um"] + cfg["metal_thickness_um"])
    for lbl, xc, _, _ in meta["contacts"]:
        ax0.text(xc, y_pin, lbl, color="white", fontsize=10.0,
                 fontweight="bold", ha="center", va="center")

    labels_reg = [
        (0, "Substrato p"), (1, "Isolação p+"),
        (2, "Buried Layer n+"), (3, "Coletor Epi n-"),
        (4, "Base p"), (5, "Emissor n+"),
        (6, "Sinker Coletor n+"), (7, "Óxido SiO₂"),
        (8, "Contatos Al (E, B, C)")
    ]
    patches = [mpatches.Patch(color=cmap_reg(idx), label=lbl) for idx, lbl in labels_reg]
    ax0.legend(handles=patches, loc="lower left", fontsize=6.8, ncol=2, framealpha=0.94)

    # --- (b) Mapa de Calor 2D (Cenário de Sobrecarga) ---
    ax1 = fig.add_subplot(gs[0, 1])
    stress = results[-1]
    im = ax1.imshow((stress["T_field"] - 273.15).T, origin="lower", extent=extent_um,
                    cmap="inferno", aspect="auto", interpolation="bilinear")
    plt.colorbar(im, ax=ax1, label="Temperatura [°C]")

    y_si = meta["y_si_top"]
    ax1.axhline(y_si, color="white", linestyle="--", linewidth=0.9, alpha=0.85)
    ax1.text(1.5, y_si + 0.45, "Interface Si / SiO₂ (Barreira Térmica)",
             color="white", fontsize=7.4, fontweight="bold")

    # Contornos dos pinos Al no mapa de calor para referência visual
    for lbl, xc, c0, c1 in meta["contacts"]:
        rect_al = mpatches.Rectangle((c0, y_si), c1 - c0, grid["dom_h_um"] - y_si,
                                     fill=False, edgecolor="#E0E0E0", linestyle=":", linewidth=0.9)
        ax1.add_patch(rect_al)
        ax1.text(xc, grid["dom_h_um"] - 1.15, lbl, color="white", fontsize=7.5,
                 fontweight="bold", ha="center", va="center",
                 bbox=dict(boxstyle="round,pad=0.12", facecolor="#000000", alpha=0.45, lw=0))

    # Retângulo ciano do hotspot calculado DINAMICAMENTE da mask_bc
    # hx, hy, hw, hh = mask_bbox_um(grid["mask_bc"], grid["dx_um"])
    # rect_bc = mpatches.Rectangle((hx, hy), hw, hh, fill=False, edgecolor="cyan",
    #                              linestyle="--", linewidth=1.3)
    # ax1.add_patch(rect_bc)
    # ax1.text(hx + 0.5 * hw, max(hy - 2.2, 1.5), "Junção B–C (Pico J·E)",
    #          color="cyan", fontsize=7.5, fontweight="bold", ha="center")

    ax1.set_title(f"(b) Mapa de Calor 2D — {stress['name']} ($T_{{máx}}={stress['T_max_C']:.1f}\\,^\\circ$C)",
                  fontweight="bold")
    ax1.set_xlabel("Posição Lateral x [µm]")
    ax1.set_ylabel("Altura y [µm]")

    # --- (c) Curvas I_C x V_CE em Diferentes Temperaturas (MDE) ---
    ax2 = fig.add_subplot(gs[1, 0])
    Vce_arr = np.linspace(0.0, 24.0, 120)
    Vbe_ref = (K_B_EV * 300.0) * np.log(2.5e-3 / bjt.Is_300)
    for T_k, ls in [(300, "-"), (373, "--"), (423, "-."), (473, ":")]:
        Ic_arr = [bjt.evaluate(Vbe_ref, v, T_k, use_re=False)["I_C"] * 1e3 for v in Vce_arr]
        ax2.plot(Vce_arr, Ic_arr, linestyle=ls, linewidth=1.6,
                 label=f"T = {T_k} K ({T_k-273.15:.0f} °C)")
    ax2.set_title(f"(c) Efeito da Temperatura em $I_C \\times V_{{CE}}$ ($V_{{BE}} = {Vbe_ref:.3f}\\,$V fixo)",
                  fontweight="bold")
    ax2.set_xlabel("Tensão Coletor–Emissor $V_{CE}$ [V]")
    ax2.set_ylabel("Corrente de Coletor $I_C$ [mA]")
    ax2.set_yscale("log")
    ax2.grid(True, which="both", linestyle=":", alpha=0.6)
    ax2.legend(fontsize=8.0)

    # --- (d) Aquecimento da Junção vs. Limites de Falha do Silício ---
    ax3 = fig.add_subplot(gs[1, 1])
    for res in results:
        ax3.plot(res["hist_t_us"], res["hist_T_max"], linewidth=1.8,
                 label=f"{res['name']} ($V_{{CE}}={res['V_CE']}\\,$V, $P={res['P_mW']:.0f}\\,$mW)")
    ax3.axhline(cfg["T_jmax_op_C"], color="#D62828", linestyle="--", linewidth=1.3,
                label=f"Limite Operacional $T_{{j,\\max}}={cfg['T_jmax_op_C']:.0f}\\,^\\circ$C")
    ax3.axhline(T_fail_C, color="#000000", linestyle=":", linewidth=1.3,
                label=f"Colapso Intrínseco ($n_i = N_{{d,epi}}$): {T_fail_C:.0f} °C")
    ax3.set_title("(d) Aquecimento da Junção vs. Limites de Falha do Silício", fontweight="bold")
    ax3.set_xlabel("Tempo Físico Simulado [µs]")
    ax3.set_ylabel("Temperatura Máxima na Junção B–C [°C]")
    ax3.grid(True, linestyle=":", alpha=0.6)
    ax3.legend(fontsize=7.3, loc="center right", bbox_to_anchor=(0.98, 0.55), framealpha=0.94)

    fig.suptitle(
        f"Simulação Eletrotérmica 2D de 1 Transistor BJT Planar NPN "
        f"(Largura E={cfg['emitter_width_um']:.0f} µm | Domínio={grid['dom_w_um']:.0f} µm)",
        fontsize=12.2, fontweight="bold", y=0.98
    )
    _save_fig_safe(fig, output_filename, dpi=300)
    plt.close(fig)
    print(f"\n  Figura salva em: {output_filename}")
    return results, grid


def main():
    run_simulation(CONFIG, output_filename="transistor_resultado.png")


if __name__ == "__main__":
    main()