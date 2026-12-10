function make_manuscript_figures(projectRoot)
% Code developed by MT with support of the ChatGPT chat function for polishing.
% Plot the manuscript's persistence and sequential error-control analyses
% from locally regenerated calibration and validation results.
% Run the principal simulations before invoking this function.
if nargin<1 || isempty(projectRoot),projectRoot=pwd;end
out=fullfile(projectRoot,'Manuscript_figures');if ~exist(out,'dir'),mkdir(out);end
T=read_pair(projectRoot,{'ttest_persistence_80_95_results','paired_ttest_persistence_80_95_results'});
A=read_pair(projectRoot,{'oneway_independent_anova_80_95_results','oneway_rm_anova_80_95_results'});
B=read_pair(projectRoot,{'twoway_interaction_independent_2x2_80_95_results','twoway_interaction_rm_2x2_80_95_results'});
D=read_pair(projectRoot,{'threeway_interaction_independent_2x2x2_80_95_results','threeway_interaction_rm_2x2x2_80_95_results'});
plot_panels(T(1),{'Independent t-test'},'assumedN','d',out,'Figure_1_independent_ttest_persistence');
plot_panels(T(2),{'Paired t-test'},'assumedN','d',out,'Figure_2_paired_ttest_persistence');
plot_panels(T,{'Independent t-test','Paired t-test'},'observedN','d',out,'Figure_3_observed_effect_ttests');
plot_panels(T,{'Independent t-test','Paired t-test'},'assumedFPR','d',out,'Figure_4_assumed_effect_ttests_FPR');
% Figure 5 includes isolated-bin FPR from the separate null revalidation.
make_figure5_with_overall_FPR(projectRoot,out);
plot_panels(A(1),{'Independent ANOVA'},'assumedN','f',out,'Figure_6_independent_ANOVA_persistence');
plot_panels(A(2),{'Repeated ANOVA'},'assumedN','f',out,'Figure_7_repeated_ANOVA_persistence');
plot_panels(A,{'Independent ANOVA','Repeated ANOVA'},'observedN','f',out,'Figure_8_observed_effect_ANOVA');
plot_panels(A,{'Independent ANOVA','Repeated ANOVA'},'assumedFPR','f',out,'Figure_9_assumed_effect_ANOVA_FPR');
plot_panels(A,{'Independent ANOVA','Repeated ANOVA'},'overallFPR','f',out,'Figure_10_observed_effect_ANOVA_FPR');
plot_panels(B,{'Independent 2x2','Repeated 2x2'},'assumedFPR','f',out,'Figure_11_assumed_2x2_FPR');
plot_panels(B,{'Independent 2x2','Repeated 2x2'},'overallFPR','f',out,'Figure_12_observed_2x2_FPR');
plot_panels(D,{'Independent 2x2x2','Repeated 2x2x2'},'assumedFPR','f',out,'Supplement_assumed_2x2x2_FPR');
plot_panels(D,{'Independent 2x2x2','Repeated 2x2x2'},'overallFPR','f',out,'Supplement_observed_2x2x2_FPR');
end

function R=read_pair(root,folders)
R=cell(1,numel(folders));
for i=1:numel(folders)
    R{i}=load(fullfile(root,folders{i},'FULL_results_80_95.mat'),'C','minAssumed','minObserved','fprAssumed','fprObserved','upperObserved');
end
end

function plot_panels(R,labels,kind,effect,out,stem)
nr=numel(R);fig=figure('Color','w','Position',[60 60 1380 420*nr]);
tl=tiledlayout(fig,nr,3,'TileSpacing','compact','Padding','compact');
cols=[.17 .53 .56;.69 .32 .39;.64 .51 .22;.43 .36 .62];
groups={1:4,9:12,5:8};family={'p thresholds','Reference BF thresholds','p-matched BF thresholds'};
for d=1:nr
    S=R{d};C=S.C;
    for g=1:3
        ax=nexttile(tl);hold(ax,'on');ids=groups{g};
        for j=1:4
            s=ids(j);name=label_for(C,s);
            for t=1:2
                if t==1,ls='-';else,ls='--';end
                switch kind
                    case 'assumedN'
                        x=C.effectGrid(:);y=S.minAssumed(:,s,t);
                    case 'observedN'
                        x=C.observedBinEdges(1:end-1)';y=S.minObserved(:,s,t);
                    case 'assumedFPR'
                        x=C.effectGrid(:);y=100*S.fprAssumed(:,s,t);
                        y(~isfinite(S.minAssumed(:,s,t)))=NaN;
                    otherwise
                        % Overall rate is one point per threshold, not per bin.
                        x=j;y=100*S.fprObserved(s,t);
                end
                if strcmp(kind,'overallFPR'),continue;end
                y(y<=0)=NaN;y(x<=0)=NaN;
                if t==1,vis='on';else,vis='off';end
                plot(ax,x,y,'Color',cols(j,:),'LineStyle',ls,'LineWidth',1.7,...
                    'DisplayName',name,'HandleVisibility',vis);
            end
        end
        if strcmp(kind,'overallFPR')
            for t=1:2
                if t==1,ls='-';mk='o';else,ls='--';mk='s';end
                y=100*S.fprObserved(ids,t);y(y<=0)=NaN;
                plot(ax,1:4,y,[ls mk],'Color',cols(t,:),'LineWidth',1.7,...
                    'DisplayName',sprintf('%d%% persistence',round(100*C.targets(t))));
                bad=S.upperObserved(ids,t)>=.05;
                plot(ax,find(bad),y(bad),mk,'Color',cols(t,:),'MarkerFaceColor','w','HandleVisibility','off');
            end
            set(ax,'XTick',1:4,'XTickLabel',arrayfun(@(s)label_for(C,s),ids,'UniformOutput',false),'XTickLabelRotation',30);
            xlim(ax,[.8 4.2]);xlabel(ax,'Evidence threshold');
        else
            set(ax,'XScale','log');
            if strcmp(kind,'observedN')
                xlabel(ax,sprintf('Observed Cohen''s %s (bin lower boundary)',effect));
            else
                xlabel(ax,sprintf('Assumed population Cohen''s %s',effect));
            end
        end
        set(ax,'YScale','log','Box','off','TickDir','out','FontSize',10,'XMinorTick','off','YMinorTick','off');
        if endsWith(kind,'FPR')
            yline(ax,5,'k:','HandleVisibility','off');ylabel(ax,'Overall false-positive rate (%)');
            ylim(ax,[.0001 100]);
        else
            if d==1 && (nr==2 || contains(labels{d},'Independent')),ylabel(ax,'Minimum N per group/cell');
            else,ylabel(ax,'Minimum complete participants');end
            ylim(ax,[3 1100]);
        end
        title(ax,sprintf('(%c) %s: %s',char(64+(d-1)*3+g),labels{d},family{g}));
        legend(ax,'Location','best','Box','off','FontSize',8);
    end
end
if ~strcmp(kind,'overallFPR'),title(tl,'Solid: 80% persistence; dashed: 95% persistence');end
exportgraphics(fig,fullfile(out,[stem '.png']),'Resolution',300);
print(fig,fullfile(out,[stem '.svg']),'-dsvg');
savefig(fig,fullfile(out,[stem '.fig']));close(fig);
end

function label=label_for(C,s)
if s<=4,label=sprintf('p < %g',C.cut(s));else,label=sprintf('BF10 >= %.5g',C.cut(s));end
end
