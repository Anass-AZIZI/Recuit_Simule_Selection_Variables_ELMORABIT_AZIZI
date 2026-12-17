// Script de test rapide du Recuit Simule sous Scilab (Dataset WDBC)
// ENSAH - Filiere ID2 (S3) | Module : Optimisation Stochastique
// Binome : Mohamed Reda EL MORABIT & Anass AZIZI | Encadrant : Pr. Amattouch M. R.

clear; clc;
rep_code = get_absolute_file_path("test_simple_recuit.sce");
exec(rep_code + "fonctions_projet.sci", -1);

// 1. Chargement des donnees et decoupage stratifie (80% Train / 20% Test)
[X, y, noms_vars] = charger_donnees_wdbc(rep_code + "../breast-cancer.csv");
[X_tr, X_te, y_tr, y_te] = decoupage_stratifie(X, y, 0.20, 42);

// 2. Standardisation sur le Train et preparation des 5 plis de validation croisee
[X_tr_s, X_te_s, mu, sigma] = standardiser_zscore(X_tr, X_te);
fold_id = creer_plis_stratifies(y_tr, 5, 42);

// 3. Execution du Recuit Simule (lambda = 0.030, T0 = 1.0, alpha = 0.92, Tmin = 1e-3, L = 5)
mprintf("--- Test du Recuit Simule sur le jeu de donnees WDBC ---\n");
tic();
[best_S, best_E, best_acc_cv, hist] = recuit_simule_selection( ...
    X_tr_s, y_tr, fold_id, 5, 0.030, 1.0, 1e-3, 0.92, 5, 42 ...
);
duree = toc();

// 4. Evaluation du sous-ensemble retenu sur l'echantillon de test independant
idx_sel = find(best_S == 1);
theta_opt = entrainer_logistique(X_tr_s(:, idx_sel), y_tr, 1.0);
[y_pred_te, prob_te] = predire_logistique(X_te_s(:, idx_sel), theta_opt);
[acc_te, prec_te, rec_te, f1_te, CM_te] = calculer_metriques(y_te, y_pred_te);

mprintf("Observations            : %d (Train = %d, Test = %d)\n", size(X,1), length(y_tr), length(y_te));
mprintf("Temps d''execution       : %.2f s (%d iterations)\n", duree, length(hist.iter));
mprintf("Variables selectionnees : %d / 30 (reduction de %.1f %%)\n", length(idx_sel), (1 - length(idx_sel)/30)*100);
mprintf("Liste des variables     : %s\n", strcat(noms_vars(idx_sel), ", "));
mprintf("Energie minimale E*     : %.4f\n", best_E);
mprintf("Exactitude CV (5 plis)  : %.2f %%\n", best_acc_cv * 100);
mprintf("Exactitude Test         : %.2f %% (Precision = %.2f %%, Rappel = %.2f %%, F1 = %.4f)\n", ...
        acc_te * 100, prec_te * 100, rec_te * 100, f1_te);
