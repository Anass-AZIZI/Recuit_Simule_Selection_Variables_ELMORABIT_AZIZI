// Script principal d'experimentation et de comparaison - Sujet 2
// Recuit simule pour la selection de variables (Dataset WDBC)
// ENSAH - Filiere ID2 (S3) | Encadrant : Pr. Amattouch M. R.
// Binome : Mohamed Reda EL MORABIT & Anass AZIZI

clear; clc;
rep_code = get_absolute_file_path("main_experiences.sce");
exec(rep_code + "fonctions_projet.sci", -1);
exec(rep_code + "fonctions_graphiques.sci", -1);

dir_fig = rep_code + "../02_figures/";
dir_img = rep_code + "../03_rapport/images/";
chemin_csv = rep_code + "../breast-cancer.csv";

mprintf("--- Projet Optimisation Stochastique : Selection de Variables (WDBC) ---\n\n");

// --- 1. Chargement, exploration et pretraitement des donnees ---
[X, y, noms_vars] = charger_donnees_wdbc(chemin_csv);
[N_obs, D_vars] = size(X);
K_cv = 5;

mprintf("1. Donnees chargees : %d observations, %d variables (NaN = %d)\n", N_obs, D_vars, sum(isnan(X)));
mprintf("   Repartition      : Benin = %d (%.2f %%) | Malin = %d (%.2f %%)\n", ...
        sum(y==0), sum(y==0)/N_obs*100, sum(y==1), sum(y==1)/N_obs*100);

[X_tr, X_te, y_tr, y_te] = decoupage_stratifie(X, y, 0.20, 42);
[X_tr_s, X_te_s, mu_tr, sigma_tr] = standardiser_zscore(X_tr, X_te);
fold_id = creer_plis_stratifies(y_tr, K_cv, 42);

mprintf("   Decoupage 80/20  : Train = %d | Test = %d\n\n", length(y_tr), length(y_te));

mprintf("2. Generation des figures d''analyse exploratoire (Figures 1 a 4)...\n");
tracer_figures_eda(X, y, noms_vars, dir_fig, dir_img);

// --- 2. Evaluation comparative des 6 methodes ---
mprintf("\n3. Execution du banc d''essai comparatif :\n");

noms_methodes = [ ...
    "Baseline (Full 30)"; ...
    "Forward Selection"; ...
    "Backward Elimination"; ...
    "LASSO (L1)"; ...
    "RFE"; ...
    "Recuit Simule (SA)" ...
];

masques_methodes = zeros(6, D_vars);
res_bench = zeros(6, 7);
CM_list = list();

// (1) Modele complet (30 variables)
tic();
m_base = ones(1, D_vars);
cv_base = evaluer_cv_logistique(X_tr_s, y_tr, m_base, fold_id, K_cv);
th_base = entrainer_logistique(X_tr_s, y_tr, 1.0);
t_base = toc();
[yp_b, pr_b] = predire_logistique(X_te_s, th_base);
[acc_b, prec_b, rec_b, f1_b, cm_b] = calculer_metriques(y_te, yp_b);
masques_methodes(1, :) = m_base;
res_bench(1, :) = [30, cv_base, acc_b, prec_b, rec_b, f1_b, t_base];
CM_list(1) = cm_b;

// (2) Selection pas a pas ascendante (Forward, 10 variables)
tic();
m_fwd = selection_forward(X_tr_s, y_tr, fold_id, K_cv, 10);
cv_fwd = evaluer_cv_logistique(X_tr_s, y_tr, m_fwd, fold_id, K_cv);
th_fwd = entrainer_logistique(X_tr_s(:, find(m_fwd==1)), y_tr, 1.0);
t_fwd = toc();
[yp_f, pr_f] = predire_logistique(X_te_s(:, find(m_fwd==1)), th_fwd);
[acc_f, prec_f, rec_f, f1_f, cm_f] = calculer_metriques(y_te, yp_f);
masques_methodes(2, :) = m_fwd;
res_bench(2, :) = [sum(m_fwd), cv_fwd, acc_f, prec_f, rec_f, f1_f, t_fwd];
CM_list(2) = cm_f;

// (3) Elimination pas a pas descendante (Backward, 10 variables)
tic();
m_bwd = elimination_backward(X_tr_s, y_tr, fold_id, K_cv, 10);
cv_bwd = evaluer_cv_logistique(X_tr_s, y_tr, m_bwd, fold_id, K_cv);
th_bwd = entrainer_logistique(X_tr_s(:, find(m_bwd==1)), y_tr, 1.0);
t_bwd = toc();
[yp_bw, pr_bw] = predire_logistique(X_te_s(:, find(m_bwd==1)), th_bwd);
[acc_bw, prec_bw, rec_bw, f1_bw, cm_bw] = calculer_metriques(y_te, yp_bw);
masques_methodes(3, :) = m_bwd;
res_bench(3, :) = [sum(m_bwd), cv_bwd, acc_bw, prec_bw, rec_bw, f1_bw, t_bwd];
CM_list(3) = cm_bw;

// (4) Regression penalisee LASSO (L1)
tic();
grille_tau = [0.006, 0.008, 0.010, 0.012, 0.015, 0.018, 0.022, 0.028, 0.035];
m_lasso = selection_lasso_l1(X_tr_s, y_tr, 0.012);
ecart_min = abs(sum(m_lasso) - 11);
for tg = 1:length(grille_tau)
    m_essai = selection_lasso_l1(X_tr_s, y_tr, grille_tau(tg));
    if (abs(sum(m_essai) - 11) < ecart_min) & (sum(m_essai) >= 10) then
        m_lasso = m_essai;
        ecart_min = abs(sum(m_essai) - 11);
    end
end
cv_las = evaluer_cv_logistique(X_tr_s, y_tr, m_lasso, fold_id, K_cv);
th_las = entrainer_logistique(X_tr_s(:, find(m_lasso==1)), y_tr, 1.0);
t_las = toc();
[yp_l, pr_l] = predire_logistique(X_te_s(:, find(m_lasso==1)), th_las);
[acc_l, prec_l, rec_l, f1_l, cm_l] = calculer_metriques(y_te, yp_l);
masques_methodes(4, :) = m_lasso;
res_bench(4, :) = [sum(m_lasso), cv_las, acc_l, prec_l, rec_l, f1_l, t_las];
CM_list(4) = cm_l;

// (5) Elimination recursive des variables (RFE, 10 variables)
tic();
m_rfe = selection_rfe(X_tr_s, y_tr, 10);
cv_rfe = evaluer_cv_logistique(X_tr_s, y_tr, m_rfe, fold_id, K_cv);
th_rfe = entrainer_logistique(X_tr_s(:, find(m_rfe==1)), y_tr, 1.0);
t_rfe = toc();
[yp_r, pr_r] = predire_logistique(X_te_s(:, find(m_rfe==1)), th_rfe);
[acc_r, prec_r, rec_r, f1_r, cm_r] = calculer_metriques(y_te, yp_r);
masques_methodes(5, :) = m_rfe;
res_bench(5, :) = [sum(m_rfe), cv_rfe, acc_r, prec_r, rec_r, f1_r, t_rfe];
CM_list(5) = cm_r;

// (6) Recuit Simule (lambda = 0.030, T0 = 1.0, alpha = 0.92, Tmin = 1e-3, L = 5)
tic();
[m_sa, best_E_sa, cv_sa, hist_sa] = recuit_simule_selection( ...
    X_tr_s, y_tr, fold_id, K_cv, 0.030, 1.0, 1e-3, 0.92, 5, 42 ...
);
th_sa = entrainer_logistique(X_tr_s(:, find(m_sa==1)), y_tr, 1.0);
t_sa = toc();
[yp_sa, pr_sa] = predire_logistique(X_te_s(:, find(m_sa==1)), th_sa);
[acc_sa, prec_sa, rec_sa, f1_sa, cm_sa] = calculer_metriques(y_te, yp_sa);
masques_methodes(6, :) = m_sa;
res_bench(6, :) = [sum(m_sa), cv_sa, acc_sa, prec_sa, rec_sa, f1_sa, t_sa];
CM_list(6) = cm_sa;

// Affichage console aligne du tableau comparatif
mprintf("   %-22s | %4s | %7s | %7s | %7s | %7s | %6s\n", ...
        "Methode", "Vars", "Acc CV", "Acc Tst", "Rappel", "F1", "Temps");
mprintf("   ----------------------------------------------------------------------------\n");
for m = 1:6
    mprintf("   %-22s | %4d | %6.2f%% | %6.2f%% | %6.2f%% | %7.4f | %5.2fs\n", ...
            noms_methodes(m), res_bench(m,1), res_bench(m,2)*100, ...
            res_bench(m,3)*100, res_bench(m,5)*100, res_bench(m,6), res_bench(m,7));
end

// --- 3. Validation de robustesse sur classifieur k-NN (k = 5) ---
tic();
cv_knn_30 = evaluer_cv_knn(X_tr_s, y_tr, m_base, fold_id, K_cv, 5);
yp_knn_30 = predire_knn(X_tr_s, y_tr, X_te_s, 5);
t_knn_30 = toc();
[acc_k30, prec_k30, rec_k30, f1_k30, cm_k30] = calculer_metriques(y_te, yp_knn_30);

tic();
idx_sa = find(m_sa == 1);
cv_knn_sa = evaluer_cv_knn(X_tr_s, y_tr, m_sa, fold_id, K_cv, 5);
yp_knn_sa = predire_knn(X_tr_s(:, idx_sa), y_tr, X_te_s(:, idx_sa), 5);
t_knn_sa = toc();
[acc_ksa, prec_ksa, rec_ksa, f1_ksa, cm_ksa] = calculer_metriques(y_te, yp_knn_sa);

mprintf("\n4. Validation non lineaire k-NN (k = 5) :\n");
mprintf("   k-NN (30 variables)   : CV = %.2f %% | Test = %.2f %% | F1 = %.4f\n", cv_knn_30*100, acc_k30*100, f1_k30);
mprintf("   k-NN (9 variables SA) : CV = %.2f %% | Test = %.2f %% | F1 = %.4f\n", cv_knn_sa*100, acc_ksa*100, f1_ksa);

// --- 4. Etude de sensibilite du parametre lambda (Front de Pareto) ---
mprintf("\n5. Etude du compromis performance / parcimonie (lambda) :\n");
valeurs_lambda = [0.001, 0.010, 0.020, 0.030, 0.050, 0.080, 0.120, 0.200];
n_lmb = length(valeurs_lambda);
res_pareto = zeros(n_lmb, 5);

for il = 1:n_lmb
    lmb = valeurs_lambda(il);
    if abs(lmb - 0.030) < 1e-9 then
        m_l = m_sa;
        cv_l = cv_sa;
    else
        [m_l, e_l, cv_l, h_l] = recuit_simule_selection( ...
            X_tr_s, y_tr, fold_id, K_cv, lmb, 1.0, 2e-3, 0.90, 4, 42 ...
        );
    end
    sel_l = find(m_l == 1);
    th_l = entrainer_logistique(X_tr_s(:, sel_l), y_tr, 1.0);
    [yp_lt, pr_lt] = predire_logistique(X_te_s(:, sel_l), th_l);
    [acc_lt, prec_lt, rec_lt, f1_lt, cm_lt] = calculer_metriques(y_te, yp_lt);
    res_pareto(il, :) = [lmb, length(sel_l), cv_l, acc_lt, f1_lt];
    mprintf("   lambda = %.3f -> %2d/30 variables | CV = %.2f %% | Test = %.2f %%\n", ...
            lmb, length(sel_l), cv_l*100, acc_lt*100);
end

// --- 5. Generation des figures de resultats (Figures 5 a 9) et export CSV ---
mprintf("\n6. Sauvegarde des figures de resultats (Figures 5 a 9) et tableaux CSV...\n");
tracer_figures_resultats(hist_sa, res_pareto, noms_methodes, res_bench, masques_methodes, CM_list, noms_vars, dir_fig, dir_img);

fd = mopen(dir_fig + "tableau_comparatif_performances.csv", "wt");
mfprintf(fd, "Methode,n_features,cv_accuracy,test_accuracy,test_precision,test_recall,test_f1,time_s\n");
for m = 1:6
    mfprintf(fd, "%s,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n", ...
             noms_methodes(m), res_bench(m,1), res_bench(m,2), res_bench(m,3), ...
             res_bench(m,4), res_bench(m,5), res_bench(m,6), res_bench(m,7));
end
mfprintf(fd, "k-NN (Complet 30 vars),30,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n", ...
         cv_knn_30, acc_k30, prec_k30, rec_k30, f1_k30, t_knn_30);
mfprintf(fd, "k-NN (Variables SA),%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n", ...
         res_bench(6,1), cv_knn_sa, acc_ksa, prec_ksa, rec_ksa, f1_ksa, t_knn_sa);
mclose(fd);

fdp = mopen(dir_fig + "tableau_pareto_lambda.csv", "wt");
mfprintf(fdp, "lambda,n_features,cv_accuracy,test_accuracy,test_f1\n");
for il = 1:n_lmb
    mfprintf(fdp, "%.3f,%d,%.4f,%.4f,%.4f\n", ...
             res_pareto(il,1), res_pareto(il,2), res_pareto(il,3), res_pareto(il,4), res_pareto(il,5));
end
mclose(fdp);

mprintf("Execution terminee. Resultats et graphiques enregistres dans 02_figures/.\n");
