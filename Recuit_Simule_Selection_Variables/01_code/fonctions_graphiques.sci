// Projet d'Optimisation Stochastique - Sujet 2
// Fonctions de trace et d'export des figures sous Scilab
// ENSAH - Filiere ID2 (S3) | Mohamed Reda EL MORABIT & Anass AZIZI
// Fichier : fonctions_graphiques.sci

function ouvrir_fig(id_fig, chemin_png, largeur, hauteur)
    if getscilabmode() == "NWNI" then
        driver("PNG");
        xinit(chemin_png);
        f = gcf();
    else
        f = scf(id_fig);
        clf(f);
    end
    f.axes_size = [largeur, hauteur];
    f.background = color(255, 255, 255);
endfunction

function fermer_fig(id_fig, chemin_png, chemin_copie)
    if getscilabmode() == "NWNI" then
        xend();
    else
        xs2png(scf(id_fig), chemin_png);
    end
    if chemin_copie <> "" then
        copyfile(chemin_png, chemin_copie);
    end
endfunction

function q = quantile_empirique(v, p)
    vs = gsort(v(:), "g", "i");
    pos = 1 + (length(vs) - 1) * p;
    lo = floor(pos);
    hi = ceil(pos);
    if lo == hi then
        q = vs(lo);
    else
        q = vs(lo) + (pos - lo) * (vs(hi) - vs(lo));
    end
endfunction

function tracer_bloc(x1, y1, x2, y2, c_fond, c_bord)
    xfpoly([x1; x2; x2; x1], [y1; y1; y2; y2], c_fond);
    if c_bord > 0 then
        xpoly([x1; x2; x2; x1], [y1; y1; y2; y2], "lines", 1);
        e = gce();
        e.foreground = c_bord;
    end
endfunction

// --- Figures 1 a 4 : Analyse exploratoire des donnees ---

function tracer_figures_eda(X, y, noms_vars, dir_fig, dir_img)
    N_obs = size(X, 1);
    nb_b = sum(y == 0);
    nb_m = sum(y == 1);

    // Figure 1 : Repartition des classes
    p1 = dir_fig + "fig1_target_distribution.png";
    ouvrir_fig(1, p1, 1100, 450);

    subplot(1, 2, 2);
    pie([nb_b, nb_m], [0, 1], ["Benin : 357 (62.7%)"; "Malin : 212 (37.3%)"]);
    xtitle("Proportion des classes diagnostiques");

    subplot(1, 2, 1);
    c_vert = color(16, 185, 129);
    c_rouge = color(239, 68, 68);
    c_noir = color(30, 41, 59);
    plot([0.4, 2.6], [0, 0], "k-");
    tracer_bloc(0.75, 0, 1.25, nb_b, c_vert, c_noir);
    tracer_bloc(1.75, 0, 2.25, nb_m, c_rouge, c_noir);
    ax = gca();
    ax.data_bounds = [0.4, 0; 2.6, 420];
    ax.x_ticks = tlist(["ticks", "locations", "labels"], [1; 2], ["Benin (B)"; "Malin (M)"]);
    ax.grid = [-1, color(226, 232, 240)];
    xstring(0.86, nb_b + 12, msprintf("%d cas", nb_b));
    xstring(1.86, nb_m + 12, msprintf("%d cas", nb_m));
    xtitle("Distribution des diagnostics (WDBC, N = 569)", "Diagnostic", "Nombre d''observations");
    fermer_fig(1, p1, dir_img + "fig1_target_distribution.png");

    // Figure 2 : Boxplots IQR sur 4 variables morphologiques
    p2 = dir_fig + "fig2_boxplots_outliers.png";
    ouvrir_fig(2, p2, 1350, 455);
    c_box = color(219, 234, 254);
    c_bord = color(29, 78, 216);
    c_med = color(185, 28, 28);

    idx_iqr = [1, 2, 3, 4];
    for k = 1:4
        subplot(1, 4, k);
        col_v = X(:, idx_iqr(k));
        q1 = quantile_empirique(col_v, 0.25);
        med_v = quantile_empirique(col_v, 0.50);
        q3 = quantile_empirique(col_v, 0.75);
        iqr_v = q3 - q1;
        b_inf = q1 - 1.5 * iqr_v;
        b_sup = q3 + 1.5 * iqr_v;

        out_pts = col_v((col_v < b_inf) | (col_v > b_sup));
        in_pts  = col_v((col_v >= b_inf) & (col_v <= b_sup));
        nb_o = length(out_pts);

        w_lo = min(in_pts);
        w_hi = max(in_pts);
        amp = max(col_v) - min(col_v);
        y_min = min([min(col_v), b_inf]) - 0.08 * amp;
        y_max = max([max(col_v), b_sup]) + 0.10 * amp;

        plot([1, 1], [w_lo, q1], "k-");
        plot([1, 1], [q3, w_hi], "k-");
        plot([0.88, 1.12], [w_lo, w_lo], "k-");
        plot([0.88, 1.12], [w_hi, w_hi], "k-");
        tracer_bloc(0.76, q1, 1.24, q3, c_box, c_bord);

        xpoly([0.76; 1.24], [med_v; med_v], "lines", 0);
        em = gce(); em.foreground = c_med; em.thickness = 3;

        plot([0.55, 1.45], [b_sup, b_sup], "r--");
        if b_inf > min(col_v) - 0.3 * amp then
            plot([0.55, 1.45], [b_inf, b_inf], "r--");
        end
        if nb_o > 0 then
            plot(ones(nb_o, 1), out_pts, "ro");
        end

        ax = gca();
        ax.data_bounds = [0.5, y_min; 1.5, y_max];
        ax.x_ticks = tlist(["ticks", "locations", "labels"], [1], [noms_vars(idx_iqr(k))]);
        xtitle(msprintf("%s (%d outliers)", noms_vars(idx_iqr(k)), nb_o), "", "Valeur");
    end
    fermer_fig(2, p2, dir_img + "fig2_boxplots_outliers.png");

    // Figure 3 : Matrice de correlation de Pearson (variables moyennes + cible)
    p3 = dir_fig + "fig3_correlation_matrix.png";
    ouvrir_fig(3, p3, 980, 830);
    cmap_corr = zeros(64, 3);
    for i = 1:32
        t = (i - 1) / 31;
        cmap_corr(i, :) = (1 - t) * [0.15, 0.39, 0.92] + t * [1, 1, 1];
    end
    for i = 33:64
        t = (i - 33) / 31;
        cmap_corr(i, :) = (1 - t) * [1, 1, 1] + t * [0.86, 0.15, 0.15];
    end
    f3 = gcf();
    f3.color_map = cmap_corr;
    c_blanc = color(255, 255, 255);
    f3.background = c_blanc;

    M_data = [X(:, 1:10), y];
    M_c = M_data - repmat(mean(M_data, "r"), N_obs, 1);
    s_n = sqrt(sum(M_c .^ 2, "r"));
    R_mat = (M_c' * M_c) ./ (s_n' * s_n);

    labels_c = ["radius"; "texture"; "perim."; "area"; "smooth."; "compact."; "concav."; "conc.pts"; "symm."; "fractal"; "DIAG."];
    n_c = 11;
    plot([0.5, n_c + 0.5], [0.5, n_c + 0.5], "w.");
    for i = 1:n_c
        for j = 1:n_c
            val_r = R_mat(i, j);
            c_idx = min(64, max(1, round((val_r + 1) / 2 * 63) + 1));
            yc = n_c - i + 1;
            tracer_bloc(j - 0.5, yc - 0.5, j + 0.5, yc + 0.5, c_idx, c_blanc);
            xstring(j - 0.28, yc - 0.12, msprintf("%.2f", val_r));
        end
    end
    ax = gca();
    ax.data_bounds = [0.5, 0.5; n_c + 0.5, n_c + 0.5];
    ax.margins = [0.14, 0.06, 0.10, 0.14];
    ax.x_ticks = tlist(["ticks", "locations", "labels"], (1:n_c)', labels_c);
    ax.y_ticks = tlist(["ticks", "locations", "labels"], (1:n_c)', labels_c($:-1:1));
    xtitle("Matrice de correlation lineaire de Pearson (Variables Mean & Cible)", "", "");
    fermer_fig(3, p3, dir_img + "fig3_correlation_matrix.png");

    // Figure 4 : Histogrammes de 4 descripteurs avec moyenne et mediane
    p4 = dir_fig + "fig4_feature_distributions.png";
    ouvrir_fig(4, p4, 1100, 800);
    c_hbar = color(59, 130, 246);
    c_hbor = color(255, 255, 255);
    c_hmoy = color(239, 68, 68);
    c_hmed = color(16, 185, 129);

    idx_dist = [1, 2, 5, 7];
    for k = 1:4
        subplot(2, 2, k);
        vd = X(:, idx_dist(k));
        moy_d = mean(vd);
        med_d = quantile_empirique(vd, 0.50);
        nb_bins = 22;
        b_edges = linspace(min(vd), max(vd), nb_bins + 1);
        counts_b = zeros(1, nb_bins);
        for b = 1:nb_bins
            if b < nb_bins then
                counts_b(b) = sum((vd >= b_edges(b)) & (vd < b_edges(b+1)));
            else
                counts_b(b) = sum((vd >= b_edges(b)) & (vd <= b_edges(b+1)));
            end
        end
        ymax_h = max(counts_b) * 1.18;
        plot([min(vd), max(vd)], [0, 0], "k-");
        for b = 1:nb_bins
            tracer_bloc(b_edges(b), 0, b_edges(b+1), counts_b(b), c_hbar, c_hbor);
        end
        xpoly([moy_d; moy_d], [0; ymax_h * 0.92], "lines", 0);
        e1 = gce(); e1.foreground = c_hmoy; e1.thickness = 3;
        xpoly([med_d; med_d], [0; ymax_h * 0.92], "lines", 0);
        e2 = gce(); e2.foreground = c_hmed; e2.thickness = 3;

        ax = gca();
        ax.data_bounds = [min(vd), 0; max(vd), ymax_h];
        legend([e1, e2], [msprintf("Moyenne : %.3f", moy_d); msprintf("Mediane : %.3f", med_d)], 1);
        xtitle("Distribution de " + noms_vars(idx_dist(k)), "Valeur", "Effectif");
    end
    fermer_fig(4, p4, dir_img + "fig4_feature_distributions.png");
endfunction

// --- Figures 5 a 9 : Convergence, Pareto et comparaisons ---

function tracer_figures_resultats(hist_sa, res_pareto, noms_methodes, res_bench, masques_methodes, CM_list, noms_vars, dir_fig, dir_img)
    // Figure 5 : Convergence du Recuit Simule
    p5 = dir_fig + "fig5_sa_convergence.png";
    ouvrir_fig(5, p5, 1420, 440);
    c_gris = color(148, 163, 184);
    c_bleu = color(37, 99, 235);
    c_orng = color(234, 88, 12);
    c_vert = color(5, 150, 105);
    it_v = hist_sa.iter(:);

    subplot(1, 3, 1);
    plot(it_v, hist_sa.E_curr(:), "-");
    e_ec = gce(); e_ec.children(1).foreground = c_gris;
    plot(it_v, hist_sa.E_best(:), "-");
    e_eb = gce(); e_eb.children(1).foreground = c_bleu; e_eb.children(1).thickness = 3;
    legend([e_ec.children(1), e_eb.children(1)], ["Energie courante E(S)"; "Meilleure energie E*"], 1);
    xtitle("Convergence de l''Energie E(S)", "Iterations", "Energie E(S)");

    subplot(1, 3, 2);
    plot(it_v, hist_sa.T(:), "-");
    e_t = gce(); e_t.children(1).foreground = c_orng; e_t.children(1).thickness = 3;
    ax = gca(); ax.log_flags = "nl";
    xtitle("Decroissance Thermique Geometrique (Log)", "Iterations", "Temperature T (echelle log)");

    subplot(1, 3, 3);
    n_it = length(it_v);
    acc_gliss = zeros(n_it, 1);
    for i = 1:n_it
        acc_gliss(i) = mean(hist_sa.accepted(max(1, i - 24):i)) * 100;
    end
    plot(it_v, acc_gliss, "-");
    e_ar = gce(); e_ar.children(1).foreground = c_vert; e_ar.children(1).thickness = 2;
    ax = gca(); ax.data_bounds = [1, 0; n_it, 105];
    xtitle("Taux d''Acceptation de Metropolis (Moy. glissante 25)", "Iterations", "Acceptation (%)");
    fermer_fig(5, p5, dir_img + "fig5_sa_convergence.png");

    // Figure 6 : Front de Pareto selon lambda
    p6 = dir_fig + "fig6_tradeoff_lambda.png";
    ouvrir_fig(6, p6, 990, 550);
    c_cv  = color(37, 99, 235);
    c_te  = color(22, 163, 74);
    c_opt = color(185, 28, 28);
    c_bas = color(100, 116, 139);

    [k_tri, ord_p] = gsort(res_pareto(:, 2), "g", "i");
    par_s = res_pareto(ord_p, :);

    plot(par_s(:, 2), par_s(:, 3) * 100, "b-o");
    e_pcv = gce(); e_pcv.children(1).foreground = c_cv; e_pcv.children(1).thickness = 2;
    plot(par_s(:, 2), par_s(:, 4) * 100, "g--s");
    e_pte = gce(); e_pte.children(1).foreground = c_te; e_pte.children(1).thickness = 2;

    y_lo = min([min(par_s(:, 3)), min(par_s(:, 4))]) * 100 - 1.5;
    y_hi = 100.2;
    k_opt = res_bench(6, 1);
    xpoly([k_opt; k_opt], [y_lo; y_hi], "lines", 0);
    e_vo = gce(); e_vo.foreground = c_opt; e_vo.line_style = 2; e_vo.thickness = 2;

    base_te = res_bench(1, 3) * 100;
    xpoly([1; 30], [base_te; base_te], "lines", 0);
    e_hb = gce(); e_hb.foreground = c_bas; e_hb.line_style = 4; e_hb.thickness = 2;

    for ip = 1:size(par_s, 1)
        xstring(par_s(ip, 2) - 0.6, par_s(ip, 3) * 100 + 0.25, msprintf("L=%.3g", par_s(ip, 1)));
    end
    ax = gca(); ax.data_bounds = [1, y_lo; 30, y_hi];
    legend([e_pcv.children(1), e_pte.children(1), e_vo, e_hb], ...
           ["Accuracy CV 5-Folds (%)"; "Accuracy Test (%)"; ...
            msprintf("Optimum SA choisi (|S|=%d, L=0.03)", k_opt); ...
            msprintf("Baseline 30 vars (%.2f%%)", base_te)], 4);
    xtitle("Compromis Performance vs Taille du Sous-ensemble (Front de Pareto)", ...
           "Nombre de variables selectionnees |S| (sur 30)", "Exactitude / Accuracy (%)");
    fermer_fig(6, p6, dir_img + "fig6_tradeoff_lambda.png");

    // Figure 7 : Matrices de confusion sur le jeu de test
    p7 = dir_fig + "fig7_confusion_matrices.png";
    ouvrir_fig(7, p7, 1220, 750);
    cmap_cm = zeros(32, 3);
    for i = 1:32
        t = (i - 1) / 31;
        cmap_cm(i, :) = (1 - t) * [0.94, 0.97, 1.0] + t * [0.12, 0.35, 0.78];
    end
    f7 = gcf(); f7.color_map = cmap_cm;
    c_cm_w = color(255, 255, 255);
    c_cm_b = color(203, 213, 225);
    f7.background = c_cm_w;

    for m = 1:6
        subplot(2, 3, m);
        cm_m = CM_list(m);
        max_cm = max(cm_m);
        plot([0.5, 2.5], [0.5, 2.5], "w.");
        for r_i = 1:2
            for c_j = 1:2
                val_c = cm_m(r_i, c_j);
                c_id = min(32, max(1, round(val_c / max_cm * 28) + 2));
                yc = 3 - r_i;
                tracer_bloc(c_j - 0.5, yc - 0.5, c_j + 0.5, yc + 0.5, c_id, c_cm_b);
                xstring(c_j - 0.12, yc - 0.08, msprintf("%d", val_c));
            end
        end
        ax = gca(); ax.data_bounds = [0.5, 0.5; 2.5, 2.5];
        ax.x_ticks = tlist(["ticks", "locations", "labels"], [1; 2], ["Benin (0)"; "Malin (1)"]);
        ax.y_ticks = tlist(["ticks", "locations", "labels"], [1; 2], ["Malin (1)"; "Benin (0)"]);
        xtitle(msprintf("%s (%d vars | Acc: %.2f%%)", noms_methodes(m), res_bench(m, 1), res_bench(m, 3)*100), ...
               "Prediction", "Realite");
    end
    fermer_fig(7, p7, dir_img + "fig7_confusion_matrices.png");

    // Figure 8 : Histogramme comparatif des metriques sur le Test Set
    p8 = dir_fig + "fig8_comparative_metrics.png";
    ouvrir_fig(8, p8, 1100, 520);
    c_m1 = color(59, 130, 246);
    c_m2 = color(249, 115, 22);
    c_m3 = color(239, 68, 68);
    c_m4 = color(16, 185, 129);
    c_wb = color(255, 255, 255);

    w_bar = 0.18;
    plot([0.4, 6.6], [0.85, 0.85], "k-");
    for m = 1:6
        tracer_bloc(m - 2*w_bar, 0.85, m - 1*w_bar, res_bench(m, 3), c_m1, c_wb);
        tracer_bloc(m - 1*w_bar, 0.85, m          , res_bench(m, 4), c_m2, c_wb);
        tracer_bloc(m          , 0.85, m + 1*w_bar, res_bench(m, 5), c_m3, c_wb);
        tracer_bloc(m + 1*w_bar, 0.85, m + 2*w_bar, res_bench(m, 6), c_m4, c_wb);
        xstring(m + 0.02, res_bench(m, 6) + 0.004, msprintf("%.3f", res_bench(m, 6)));
    end
    xpoly([0; 0], [0; 0], "lines", 0); l1 = gce(); l1.foreground = c_m1; l1.thickness = 6;
    xpoly([0; 0], [0; 0], "lines", 0); l2 = gce(); l2.foreground = c_m2; l2.thickness = 6;
    xpoly([0; 0], [0; 0], "lines", 0); l3 = gce(); l3.foreground = c_m3; l3.thickness = 6;
    xpoly([0; 0], [0; 0], "lines", 0); l4 = gce(); l4.foreground = c_m4; l4.thickness = 6;

    ax = gca(); ax.data_bounds = [0.4, 0.85; 6.6, 1.025];
    ax.x_ticks = tlist(["ticks", "locations", "labels"], (1:6)', ...
        ["Baseline (30)"; "Forward (10)"; "Backward (10)"; ...
         msprintf("LASSO (%d)", res_bench(4,1)); "RFE (10)"; msprintf("Recuit SA (%d)", res_bench(6,1))]);
    legend([l1, l2, l3, l4], ["Accuracy"; "Precision"; "Rappel (Sensibilite)"; "F1-Score"], 4);
    xtitle("Comparaison multicritere des performances sur le jeu de test", "", "Score");
    fermer_fig(8, p8, dir_img + "fig8_comparative_metrics.png");

    // Figure 9 : Matrice de consensus des variables selectionnees
    p9 = dir_fig + "fig9_features_selected_comparison.png";
    ouvrir_fig(9, p9, 1300, 550);
    c_inact = color(241, 245, 249);
    c_actif = color(30, 58, 138);
    c_bord9 = color(255, 255, 255);

    mat_sel5 = masques_methodes(2:6, :);
    freq_vars = sum(mat_sel5, "r");
    [freq_tri, ord_f] = gsort(freq_vars, "g", "d");
    mat_tri = mat_sel5(:, ord_f);
    noms_tri = noms_vars(ord_f);

    short_labels = emptystr(30, 1);
    for j = 1:30
        nm = noms_tri(j);
        nm = strsubst(nm, "_mean", "_m");
        nm = strsubst(nm, "_worst", "_w");
        nm = strsubst(nm, "concave points", "conc_pts");
        nm = strsubst(nm, "fractal_dimension", "frac_dim");
        nm = strsubst(nm, "perimeter", "perim");
        nm = strsubst(nm, "smoothness", "smooth");
        nm = strsubst(nm, "compactness", "compact");
        nm = strsubst(nm, "concavity", "concav");
        nm = strsubst(nm, "symmetry", "symm");
        nm = strsubst(nm, "texture", "tex");
        nm = strsubst(nm, "radius", "rad");
        short_labels(j) = nm;
    end

    plot([0.5, 30.5], [0.5, 5.5], "w.");
    for r_i = 1:5
        for c_j = 1:30
            yc = 6 - r_i;
            if mat_tri(r_i, c_j) == 1 then
                tracer_bloc(c_j - 0.5, yc - 0.5, c_j + 0.5, yc + 0.5, c_actif, c_bord9);
            else
                tracer_bloc(c_j - 0.5, yc - 0.5, c_j + 0.5, yc + 0.5, c_inact, c_bord9);
            end
            if r_i == 1 then
                xstring(c_j - 0.25, 5.58, msprintf("%d/5", freq_tri(c_j)));
            end
        end
    end
    for c_j = 1:30
        xstring(c_j - 0.25, 0.38, short_labels(c_j), 55);
    end
    ax = gca();
    ax.data_bounds = [0.3, -0.75; 30.7, 6.0];
    ax.margins = [0.14, 0.03, 0.10, 0.12];
    ax.x_ticks = tlist(["ticks", "locations", "labels"], [], []);
    ax.y_ticks = tlist(["ticks", "locations", "labels"], (1:5)', ...
        ["Recuit Simule (SA)"; "RFE"; "LASSO (L1)"; "Backward"; "Forward"]);
    xtitle("Matrice de consensus des variables selectionnees (ordonnees par frequence sur 5 methodes)", ...
           "Descripteurs morphologiques WDBC (5/5 = unanimite des methodes)", "");
    fermer_fig(9, p9, dir_img + "fig9_features_selected_comparison.png");
endfunction
