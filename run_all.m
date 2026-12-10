function run_all(mode)
% Code developed by MT with support of the ChatGPT chat function for polishing.
% RUN_ALL  Regenerate sequential stopping simulations and manuscript figures.
%   run_all                All principal and additional designs.
%   run_all('principal')   The eight principal designs, robustness and transfer.
%   run_all('figures')     Plot previously regenerated results only.
% Run from the repository root. Results are generated locally, never bundled.
if nargin<1 || isempty(mode),mode='all';end
mode=validatestring(mode,{'all','principal','figures'});
root=fileparts(mfilename('fullpath'));old=pwd;cleanup=onCleanup(@()cd(old));
cd(root);addpath(fullfile(root,'01_t_tests'),fullfile(root,'02_one_way_ANOVAs'),...
 fullfile(root,'03_factorial_interactions'),fullfile(root,'04_robustness'),fullfile(root,'05_figures'));
if ~strcmp(mode,'figures')
    core={'standalone_ttest_persistence_80_95_v2','standalone_paired_ttest_persistence_80_95', ...
        'oneway_independent_anova_persistence_80_95','oneway_rm_anova_persistence_80_95', ...
        'twoway_interaction_independent_2x2_80_95','twoway_interaction_rm_2x2_80_95', ...
        'threeway_interaction_independent_2x2x2_80_95','threeway_interaction_rm_2x2x2_80_95'};
    extra={'oneway_independent_anova_5levels_80_95','oneway_rm_anova_5levels_80_95', ...
        'oneway_independent_anova_8levels_80_95','oneway_rm_anova_8levels_80_95', ...
        'twoway_interaction_independent_2x3_80_95','twoway_interaction_rm_2x3_80_95', ...
        'twoway_interaction_independent_2x4_80_95','twoway_interaction_rm_2x4_80_95', ...
        'twoway_interaction_independent_3x3_80_95','twoway_interaction_rm_3x3_80_95', ...
        'threeway_interaction_independent_2x2x3_80_95','threeway_interaction_rm_2x2x3_80_95'};
    jobs=core;if strcmp(mode,'all'),jobs=[jobs extra];end
    for j=1:numel(jobs)
        fprintf('\nRunning %s\n',jobs{j});feval(jobs{j},'all');
    end
    revalidate_ttests_FPR_by_effect_or_bin(root);
    check_anova_transfer(root,200000);
    focused_robustness_all_thresholds(root,24000);
    rb={'robust_independent_heteroscedasticity','robust_independent_distribution', ...
        'robust_rm_distribution','robust_rm_sphericity_3levels'};
    if strcmp(mode,'all'),rb=[rb {'robust_rm_sphericity_5levels','robust_rm_sphericity_8levels'}];end
    for j=1:numel(rb),feval(rb{j},'full');end
end
make_manuscript_figures(root);
fprintf('\nCompleted requested analysis (%s).\n',mode);
end
