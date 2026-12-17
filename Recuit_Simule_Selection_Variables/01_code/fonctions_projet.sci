// Projet d'Optimisation Stochastique - Sujet 2
// Recuit simule pour la selection de variables (Dataset WDBC)
// ENSAH - Filiere ID2 (S3) | Encadrant : Pr. Amattouch M. R.
// Binome : Mohamed Reda EL MORABIT & Anass AZIZI
// Fichier : fonctions_projet.sci

// --- 1. Chargement et preparation des donnees ---

function [X, y, noms_vars] = charger_donnees_wdbc(chemin_csv)
    donnees = csvRead(chemin_csv, ",", ".", "string");
    noms_vars = stripblanks(donnees(1, 3:32));
    diagnostic = stripblanks(donnees(2:$, 2));

    // Encodage binaire : Malin (M) = 1, Benin (B) = 0
    y = double(diagnostic == "M");
    X = strtod(donnees(2:$, 3:32));
endfunction

function [X_tr, X_te, y_tr, y_te] = decoupage_stratifie(X, y, prop_test, graine)
    rand("seed", graine);
    idx0 = find(y == 0);
    idx1 = find(y == 1);

    [v_tmp, p0] = gsort(rand(1, length(idx0)), "g", "i");
    [v_tmp, p1] = gsort(rand(1, length(idx1)), "g", "i");
    idx0 = idx0(p0);
    idx1 = idx1(p1);

    n0_te = round(prop_test * length(idx0));
    n1_te = round(prop_test * length(idx1));

    te_idx = [idx0(1:n0_te), idx1(1:n1_te)];
    tr_idx = [idx0(n0_te+1:$), idx1(n1_te+1:$)];

    [v_tmp, ptr] = gsort(rand(1, length(tr_idx)), "g", "i");
    [v_tmp, pte] = gsort(rand(1, length(te_idx)), "g", "i");
    tr_idx = tr_idx(ptr);
    te_idx = te_idx(pte);

    X_tr = X(tr_idx, :);
    y_tr = y(tr_idx);
    X_te = X(te_idx, :);
    y_te = y(te_idx);
endfunction

function [X_tr_s, X_te_s, mu, sigma] = standardiser_zscore(X_tr, X_te)
    // Parametres estimes sur l'echantillon d'entrainement uniquement
    mu = mean(X_tr, "r");
    sigma = stdev(X_tr, "r");
    sigma(sigma < 1e-12) = 1.0;

    n_tr = size(X_tr, 1);
    n_te = size(X_te, 1);
    X_tr_s = (X_tr - repmat(mu, n_tr, 1)) ./ repmat(sigma, n_tr, 1);
    X_te_s = (X_te - repmat(mu, n_te, 1)) ./ repmat(sigma, n_te, 1);
endfunction

function fold_id = creer_plis_stratifies(y_tr, K, graine)
    rand("seed", graine);
    fold_id = zeros(length(y_tr), 1);

    idx0 = find(y_tr == 0);
    idx1 = find(y_tr == 1);
    [v_tmp, p0] = gsort(rand(1, length(idx0)), "g", "i");
    [v_tmp, p1] = gsort(rand(1, length(idx1)), "g", "i");
    idx0 = idx0(p0);
    idx1 = idx1(p1);

    for i = 1:length(idx0)
        fold_id(idx0(i)) = modulo(i - 1, K) + 1;
    end
    for i = 1:length(idx1)
        fold_id(idx1(i)) = modulo(i - 1, K) + 1;
    end
endfunction

// --- 2. Regression logistique (methode de Newton) et evaluation ---

function theta = entrainer_logistique(X, y, reg_l2)
    [m, d] = size(X);
    X_aug = [ones(m, 1), X];
    theta = zeros(d + 1, 1);
    reg_vec = [0; reg_l2 * ones(d, 1)];
    reg_mat = diag(reg_vec);

    for it = 1:15
        z = min(max(X_aug * theta, -30), 30);
        p = 1 ./ (1 + exp(-z));

        // Gradient et Hessienne de l'entropie croisee penalisee L2
        grad = X_aug' * (p - y) + reg_vec .* theta;
        w_diag = max(p .* (1 - p), 1e-6);
        H = X_aug' * (X_aug .* repmat(w_diag, 1, d + 1)) + reg_mat;

        pas = H \ grad;
        theta = theta - pas;
        if max(abs(pas)) < 1e-5 then
            break;
        end
    end
endfunction

function [y_pred, proba] = predire_logistique(X, theta)
    m = size(X, 1);
    z = min(max([ones(m, 1), X] * theta, -30), 30);
    proba = 1 ./ (1 + exp(-z));
    y_pred = double(proba >= 0.5);
endfunction

function [acc, prec, rec, f1, CM] = calculer_metriques(y_vrai, y_pred)
    TP = sum((y_vrai == 1) & (y_pred == 1));
    TN = sum((y_vrai == 0) & (y_pred == 0));
    FP = sum((y_vrai == 0) & (y_pred == 1));
    FN = sum((y_vrai == 1) & (y_pred == 0));

    acc = (TP + TN) / length(y_vrai);
    prec = 0.0;
    rec = 0.0;
    f1 = 0.0;

    if (TP + FP) > 0 then prec = TP / (TP + FP); end
    if (TP + FN) > 0 then rec = TP / (TP + FN); end
    if (prec + rec) > 0 then f1 = 2 * prec * rec / (prec + rec); end

    CM = [TN, FP; FN, TP];
endfunction

function acc_moy = evaluer_cv_logistique(X_tr, y_tr, masque, fold_id, K)
    sel = find(masque == 1);
    if isempty(sel) then
        acc_moy = 0.0;
        return;
    end
    X_sub = X_tr(:, sel);
    scores = zeros(K, 1);
    for f = 1:K
        tr_f = find(fold_id <> f);
        va_f = find(fold_id == f);
        theta = entrainer_logistique(X_sub(tr_f, :), y_tr(tr_f), 1.0);
        [yp, pr_tmp] = predire_logistique(X_sub(va_f, :), theta);
        scores(f) = mean(double(yp == y_tr(va_f)));
    end
    acc_moy = mean(scores);
endfunction

// --- 3. Recuit simule pour la selection de variables ---

function k = tirer_entier(n_max)
    k = min(n_max, floor(rand() * n_max) + 1);
endfunction

function S_voisin = generer_voisin(S)
    // Voisinage combinatoire : Ajout (40%), Retrait (40%), Echange (20%)
    D = length(S);
    S_voisin = S;
    actifs = find(S == 1);
    inactifs = find(S == 0);
    u = rand();

    if (u < 0.40) & (~isempty(inactifs)) then
        k = inactifs(tirer_entier(length(inactifs)));
        S_voisin(k) = 1;
    elseif (u < 0.80) & (length(actifs) > 1) then
        k = actifs(tirer_entier(length(actifs)));
        S_voisin(k) = 0;
    elseif (~isempty(actifs)) & (~isempty(inactifs)) then
        k_off = actifs(tirer_entier(length(actifs)));
        k_on  = inactifs(tirer_entier(length(inactifs)));
        S_voisin(k_off) = 0;
        S_voisin(k_on)  = 1;
    else
        k = tirer_entier(D);
        S_voisin(k) = 1 - S_voisin(k);
        if sum(S_voisin) == 0 then S_voisin(k) = 1; end
    end
endfunction

function [best_S, best_E, best_acc, hist] = recuit_simule_selection(X_tr, y_tr, fold_id, K, lambda_pen, T0, Tmin, alpha, palier_L, graine)
    rand("seed", graine);
    D = size(X_tr, 2);

    // Initialisation aleatoire du sous-ensemble
    S_curr = double(rand(1, D) < 0.5);
    if sum(S_curr) == 0 then
        S_curr(tirer_entier(D)) = 1;
    end

    acc_curr = evaluer_cv_logistique(X_tr, y_tr, S_curr, fold_id, K);
    E_curr = (1.0 - acc_curr) + lambda_pen * (sum(S_curr) / D);

    best_S = S_curr;
    best_E = E_curr;
    best_acc = acc_curr;

    T = T0;
    iter = 0;

    h_iter = []; h_T = []; h_Ec = []; h_Eb = [];
    h_ac = []; h_ab = []; h_k = []; h_acc_m = [];

    while T > Tmin
        for l = 1:palier_L
            iter = iter + 1;
            S_cand = generer_voisin(S_curr);
            nb_cand = sum(S_cand);

            if nb_cand == 0 then
                E_cand = 1e5;
                acc_cand = 0.0;
            else
                acc_cand = evaluer_cv_logistique(X_tr, y_tr, S_cand, fold_id, K);
                E_cand = (1.0 - acc_cand) + lambda_pen * (nb_cand / D);
            end

            delta_E = E_cand - E_curr;

            // Critere d'acceptation de Metropolis
            if delta_E <= 0 then
                accepte = 1;
            else
                if rand() < exp(-delta_E / T) then
                    accepte = 1;
                else
                    accepte = 0;
                end
            end

            if accepte == 1 then
                S_curr = S_cand;
                E_curr = E_cand;
                acc_curr = acc_cand;
                if E_curr < best_E then
                    best_S = S_curr;
                    best_E = E_curr;
                    best_acc = acc_curr;
                end
            end

            h_iter($+1) = iter;
            h_T($+1) = T;
            h_Ec($+1) = E_curr;
            h_Eb($+1) = best_E;
            h_ac($+1) = acc_curr;
            h_ab($+1) = best_acc;
            h_k($+1) = sum(S_curr);
            h_acc_m($+1) = accepte;
        end
        T = alpha * T;
    end

    hist = struct("iter", h_iter, "T", h_T, "E_curr", h_Ec, "E_best", h_Eb, ...
                  "acc_curr", h_ac, "acc_best", h_ab, "n_vars", h_k, "accepted", h_acc_m);
endfunction

// --- 4. Methodes de reference (Forward, Backward, LASSO, RFE) ---

function mask_fwd = selection_forward(X_tr, y_tr, fold_id, K, k_cible)
    D = size(X_tr, 2);
    mask_fwd = zeros(1, D);
    for etape = 1:k_cible
        candidats = find(mask_fwd == 0);
        meilleur_sc = -1.0;
        meilleur_j = candidats(1);
        for c = 1:length(candidats)
            j = candidats(c);
            m_test = mask_fwd;
            m_test(j) = 1;
            sc = evaluer_cv_logistique(X_tr, y_tr, m_test, fold_id, K);
            if sc > meilleur_sc then
                meilleur_sc = sc;
                meilleur_j = j;
            end
        end
        mask_fwd(meilleur_j) = 1;
    end
endfunction

function mask_bwd = elimination_backward(X_tr, y_tr, fold_id, K, k_cible)
    D = size(X_tr, 2);
    mask_bwd = ones(1, D);
    while sum(mask_bwd) > k_cible
        actifs = find(mask_bwd == 1);
        meilleur_sc = -1.0;
        j_retirer = actifs(1);
        for c = 1:length(actifs)
            j = actifs(c);
            m_test = mask_bwd;
            m_test(j) = 0;
            sc = evaluer_cv_logistique(X_tr, y_tr, m_test, fold_id, K);
            if sc > meilleur_sc then
                meilleur_sc = sc;
                j_retirer = j;
            end
        end
        mask_bwd(j_retirer) = 0;
    end
endfunction

function mask_lasso = selection_lasso_l1(X_tr, y_tr, tau_l1)
    // Descente de coordonnees avec operateur de seuillage doux (penalite L1)
    [m, D] = size(X_tr);
    w = zeros(D, 1);
    b = mean(y_tr);
    r = y_tr - b;
    col_sq = sum(X_tr .^ 2, "r")';
    seuil = m * tau_l1;

    for iter = 1:250
        w_prec = w;
        r = r + b;
        b = mean(r);
        r = r - b;

        for j = 1:D
            xj = X_tr(:, j);
            rho = xj' * (r + xj * w(j));
            if rho > seuil then
                w_j = (rho - seuil) / col_sq(j);
            elseif rho < -seuil then
                w_j = (rho + seuil) / col_sq(j);
            else
                w_j = 0.0;
            end
            if w_j <> w(j) then
                r = r - xj * (w_j - w(j));
                w(j) = w_j;
            end
        end
        if max(abs(w - w_prec)) < 1e-6 then
            break;
        end
    end

    mask_lasso = double((abs(w) > 1e-4)');
    if sum(mask_lasso) == 0 then
        [v_tmp, idx_max] = max(abs(w));
        mask_lasso(idx_max) = 1;
    end
endfunction

function mask_rfe = selection_rfe(X_tr, y_tr, k_cible)
    // Elimination recursive de la variable au plus faible poids absolu
    D = size(X_tr, 2);
    mask_rfe = ones(1, D);
    while sum(mask_rfe) > k_cible
        actifs = find(mask_rfe == 1);
        theta = entrainer_logistique(X_tr(:, actifs), y_tr, 1.0);
        [v_tmp, pos_min] = min(abs(theta(2:$)));
        mask_rfe(actifs(pos_min)) = 0;
    end
endfunction

// --- 5. Classifieur non lineaire des k plus proches voisins (k-NN) ---

function y_pred = predire_knn(X_ref, y_ref, X_test, k_voisins)
    n_ref = size(X_ref, 1);
    n_q = size(X_test, 1);
    y_pred = zeros(n_q, 1);

    // Matrice des distances euclidiennes au carre entre X_test et X_ref
    norm_q = sum(X_test .^ 2, "c");
    norm_r = sum(X_ref .^ 2, "c")';
    dist2 = repmat(norm_q, 1, n_ref) + repmat(norm_r, n_q, 1) - 2 * (X_test * X_ref');

    for i = 1:n_q
        [v_tmp, ord] = gsort(dist2(i, :), "g", "i");
        y_pred(i) = double(mean(y_ref(ord(1:k_voisins))) >= 0.5);
    end
endfunction

function cv_acc = evaluer_cv_knn(X_tr, y_tr, masque, fold_id, K, k_voisins)
    X_sub = X_tr(:, find(masque == 1));
    scores = zeros(K, 1);
    for f = 1:K
        tr_f = find(fold_id <> f);
        va_f = find(fold_id == f);
        yp = predire_knn(X_sub(tr_f, :), y_tr(tr_f), X_sub(va_f, :), k_voisins);
        scores(f) = mean(double(yp == y_tr(va_f)));
    end
    cv_acc = mean(scores);
endfunction
