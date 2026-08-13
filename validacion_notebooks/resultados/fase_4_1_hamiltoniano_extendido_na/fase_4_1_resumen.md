# Resumen Fase 4.1 - Hamiltoniano extendido y NA minimo

## Coeficientes fisicos a priori
                        value
u_min_1_per_um       1.333333
u_max_1_per_um       2.631579
delta_u_1_per_um     1.298246
T_max_um             6.240000
Phi_span_rad        50.900415
k_phase_index       16.202105
rho_C                0.444444
a0_identity          5.062474
a2_phase             1.000000
a4_phase_curvature   0.246154
ell_c_layers         2.000000
local_pair_budget    0.221060
gamma_na             0.043666

## Mejores correlaciones zero-fit contra D_stat
     dataset                 score  pearson  spearman
fase_3_7_100    Hsuper_struct_unit 0.784806  0.871371
fase_3_7_100       Hna_struct_unit 0.772653  0.848509
fase_3_7_100      Hna_struct_gamma 0.772653  0.848509
fase_3_7_100   Hsuper_struct_gamma 0.750398  0.806109
fase_3_7_100    Hna_shuffled_gamma 0.742517  0.799400
fase_3_7_100                H_I_H4 0.738734  0.793723
fase_3_7_100 Hsuper_shuffled_gamma 0.739194  0.793495
fase_3_7_100     Hdiag_phys_matrix 0.738765  0.793375
fase_3_8_500   Hsuper_struct_gamma 0.659184  0.856384
fase_3_8_500    Hna_shuffled_gamma 0.652770  0.855689
fase_3_8_500 Hsuper_shuffled_gamma 0.651868  0.851846
fase_3_8_500                H_I_H4 0.652112  0.851580
fase_3_8_500             H_I_H2_H4 0.651695  0.851560
fase_3_8_500     Hdiag_phys_matrix 0.651695  0.851560
fase_3_8_500                H_I_H2 0.651892  0.851556
fase_3_8_500                   E_I 0.652243  0.851504

## Estadistica de matrices
               matrix  diag_norm  offdiag_norm  mixing_ratio  eig_min  eig_max     trace
    Hdiag_phys_matrix   8.216387      0.000000      0.000000 0.440409 2.688838 48.000000
     Hna_struct_gamma   0.303675      0.265995      0.875922 0.000056 0.124455  2.095974
      Hna_struct_unit   6.954467      6.091571      0.875922 0.001289 2.850155 48.000000
   Hna_shuffled_gamma   0.302846      0.149014      0.492047 0.002309 0.088643  2.095974
  Hsuper_struct_gamma   8.115984      0.254866      0.031403 0.425996 2.619622 48.000000
   Hsuper_struct_unit   7.259863      3.045786      0.419538 0.230525 2.270513 48.000000
Hsuper_shuffled_gamma   8.117896      0.142780      0.017588 0.445845 2.618547 48.000000

## Nota metodologica
Los coeficientes `a_j(C)` usados en la metrica son funciones de contraste, fase y presupuesto local de capas. El ajuste NNLS guardado en `diagnostic_nnls_coefficients.csv` es solo una lectura posterior de los datos, no una definicion de dificultad.
