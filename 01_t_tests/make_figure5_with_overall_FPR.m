function make_figure5_with_overall_FPR(projectRoot, outputDir)
% Code developed by MT with support of the ChatGPT chat function for polishing.
% Recreate Figure 5 from saved t-test validation CSVs, adding overall FPR.
% Usage: make_figure5_with_overall_FPR(pwd)
% Run from p-value2.0, or pass its full path. No simulations are rerun.
% A-C and E-G: isolated-bin qualifying probability (not additive).
% D and H: overall FPR of the complete adaptive rule.
% Solid = 80% checkpoint persistence; dashed = 95%.
% Open markers on D/H indicate failure of one-sided Wilson upper < 5%.

if nargin < 1 || isempty(projectRoot), projectRoot = pwd; end
if nargin < 2 || isempty(outputDir), outputDir = projectRoot; end
if ~exist(outputDir,'dir'), mkdir(outputDir); end

folders = {'ttest_persistence_80_95_results', ...
           'paired_ttest_persistence_80_95_results'};
designs = {'Independent','Paired'};
families = {'p thresholds','Reference BF thresholds','p-matched BF thresholds'};
targets = [.80 .95];
styles = {'-','--'};
% Approximate the four threshold colours in the original Figure 5.
binColors = [.16 .55 .58; .72 .34 .43; .65 .52 .22; .43 .34 .64];
familyColors = binColors([1 2 4],:);
familyMarkers = {'o','s','^'};
familyLabels = {'p thresholds','Reference BF','p-matched BF'};

f = figure('Color','w','Position',[30 40 1860 950]);
layout = tiledlayout(f,2,4,'TileSpacing','compact','Padding','compact');

for d = 1:2
    source = fullfile(projectRoot,folders{d});
    B = readtable(fullfile(source,'FPR_BY_OBSERVED_BIN.csv'),'TextType','string');
    S = readtable(fullfile(source,'FPR_BY_THRESHOLD_SUMMARY.csv'),'TextType','string');
    assert(height(S)==24 && all(S.null_trajectories==800000), ...
        'Expected full 800000-trajectory validation, not smoke-test output.');
    assert(all(B.null_trajectories==800000),'Unexpected bin validation count.');
    assert(all(abs(S.overall_observed_FPR-S.sum_firststop_bin_FPR)<1e-12), ...
        'First-stop contributions do not sum to overall FPR.');
    assert(all(B.designName==string(lower(designs{d}))) && ...
           all(S.designName==string(lower(designs{d}))), 'Design mismatch.');
    % Order each family from least to most stringent, consistently across designs.
    cutoffs = cell(1,3);
    overall = nan(4,3,2);
    upper = nan(4,3,2);
    for g = 1:3
        cutoffs{g} = sort(unique(S.threshold(family_mask(S.criterion,g))));
        if g==1, cutoffs{g}=flipud(cutoffs{g}(:)); end
        assert(numel(cutoffs{g})==4,'Expected four thresholds in each family.');
        ax = nexttile(layout,(d-1)*4+g); hold(ax,'on');
        for q = 1:4
            cutoff = cutoffs{g}(q);
            for t = 1:2
                ids = family_mask(B.criterion,g) & near(B.threshold,cutoff) & ...
                    abs(B.persistence_target-targets(t))<1e-9;
                assert(any(ids),'Missing bin results.');
                [x,ord] = sort(B.bin_lower(ids));
                y = 100*B.isolated_bin_FPR(ids);
                n = B.minimum_N(ids);
                y = y(ord); n = n(ord);
                % Nonpositive values cannot be plotted on a log axis.
                y(y<=0 | ~isfinite(n) | x<=0) = NaN;
                x(x<=0) = NaN;
                h = plot(ax,x,y,'Color',binColors(q,:), ...
                    'LineStyle',styles{t},'LineWidth',1.55, ...
                    'DisplayName',threshold_label(g,cutoff));
                if t==2, h.HandleVisibility='off'; end
                sid = family_mask(S.criterion,g) & near(S.threshold,cutoff) & ...
                    abs(S.persistence_target-targets(t))<1e-9;
                assert(nnz(sid)==1,'Missing or duplicate overall FPR result.');
                overall(q,g,t)=100*S.overall_observed_FPR(sid);
                upper(q,g,t)=100*S.overall_upper95(sid);
                % Check both files give the same overall rate.
                assert(all(abs(B.overall_FPR(ids)-S.overall_observed_FPR(sid))<1e-12), ...
                    'Bin and summary CSVs disagree.');
            end
        end
        set(ax,'XScale','log','YScale','log', ...
            'XLim',[.095 6.25],'XTick',[.1 .2 .3 .5 1 2 4 6], ...
            'XTickLabel',{'0.1','0.2','0.3','0.5','1','2','4','6'});
        common_style(ax);
        xlabel(ax,'Observed |d| (bin lower boundary)');
        if g==1, ylabel(ax,'Isolated-bin false-positive rate (%)'); end
        title(ax,sprintf('(%c) %s — %s',char('A'+(d-1)*4+g-1), ...
            designs{d},families{g}),'FontWeight','bold','FontSize',11);
        legend(ax,'Location','northeast','Box','off','FontSize',8,'AutoUpdate','off');
    end

    % Fourth column: actual procedure-wide FPRs, not sums of isolated bins.
    ax = nexttile(layout,(d-1)*4+4); hold(ax,'on');
    for g = 1:3
        for t = 1:2
            y = overall(:,g,t); y(y<=0)=NaN;
            h = plot(ax,1:4,y,'Color',familyColors(g,:), ...
                'LineStyle',styles{t},'LineWidth',1.9, ...
                'Marker',familyMarkers{g},'MarkerSize',5, ...
                'MarkerFaceColor',familyColors(g,:), ...
                'DisplayName',familyLabels{g});
            if t==2, h.HandleVisibility='off'; end
            % Open markers indicate that the upper confidence bound is >= 5%.
            failed = upper(:,g,t)>=5 & isfinite(y);
            if any(failed)
                ix=find(failed);
                plot(ax,ix,y(ix),'LineStyle','none','Marker',familyMarkers{g}, ...
                    'MarkerSize',7,'MarkerFaceColor','w', ...
                    'MarkerEdgeColor',familyColors(g,:),'LineWidth',1.4, ...
                    'HandleVisibility','off');
            end
        end
    end
    yline(ax,5,':','5%','Color',[.35 .35 .35],'LineWidth',1.2, ...
        'HandleVisibility','off','LabelHorizontalAlignment','right');
    set(ax,'YScale','log','XLim',[.8 4.2],'XTick',1:4, ...
        'XTickLabel',{'1','2','3','4'});
    common_style(ax);
    xlabel(ax,'Threshold rank (least to most stringent)');
    ylabel(ax,'Overall false-positive rate (%)');
    title(ax,sprintf('(%c) %s — overall FPR',char('A'+(d-1)*4+3), ...
        designs{d}),'FontWeight','bold','FontSize',11);
    legend(ax,'Location','southwest','Box','off','FontSize',8,'AutoUpdate','off');
end

xlabel(layout, ['Solid: 80% persistence     |     Dashed: 95% persistence' ...
    '     |     Open markers in D/H: upper 95% Wilson bound >= 5%'], ...
    'FontSize',10);
% Use a new stem so the previous Figure 5 is not overwritten.
stem = fullfile(outputDir,'Figure_5_observed_effect_FPR_with_overall');
set(f,'PaperPositionMode','auto','Renderer','painters');
print(f,[stem '.png'],'-dpng','-r300');
try, print(f,[stem '.svg'],'-dsvg');
catch ME, warning('SVG export failed: %s',ME.message); end
savefig(f,[stem '.fig']);
fprintf('Saved %s (.png, .svg, .fig)\n',stem);
end

function yes = family_mask(labels,g)
labels = string(labels);
switch g
    case 1, yes=startsWith(labels,'p <');
    case 2, yes=contains(labels,'(reference)');
    case 3, yes=contains(labels,'n50 matching');
end
end

function yes = near(x,v)
yes = abs(x-v)<1e-9*max(1,abs(v));
end

function s = threshold_label(g,v)
if g==1, s=sprintf('p < %g',v);
else, s=sprintf('BF_{10} >= %.5g',v); end
end

function common_style(ax)
% Shared y-scale to make the bin and overall plots comparable.
set(ax,'YLim',[.0001 20],'YTick',[.0001 .001 .01 .1 1 5 10], ...
    'YTickLabel',{'0.0001','0.001','0.01','0.1','1','5','10'}, ...
    'FontName','Arial','FontSize',9,'Box','off','TickDir','out', ...
    'LineWidth',.8,'XMinorTick','off','YMinorTick','off');
grid(ax,'off');
end

