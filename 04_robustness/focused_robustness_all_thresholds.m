function results = focused_robustness_all_thresholds(projectRoot,nNull)
% Code developed by MT with support of the ChatGPT chat function for polishing.
% Evaluate the ORIGINAL 95%-persistence observed-effect minimum-N rules
% under selected departures from the reference model. Null validation only.
% From repository root: focused_robustness_all_thresholds(pwd,24000).
% Requires the regenerated FULL_results_80_95.mat files for the eight
% principal designs. All twelve thresholds are evaluated at the original
% scheduled checkpoints. No persistence calibration is repeated here.
if nargin<1 || isempty(projectRoot),projectRoot=pwd;end
if nargin<2 || isempty(nNull),nNull=24000;end
validateattributes(nNull,{'numeric'},{'scalar','positive','integer','finite'});
spec={
 'Independent t-test','t_ind',2,1,false,'ttest_persistence_80_95_results';
 'Paired t-test','t_pair',2,1,true,'paired_ttest_persistence_80_95_results';
 'Independent one-way ANOVA','one_ind',3,2,false,'oneway_independent_anova_80_95_results';
 'Repeated one-way ANOVA','one_rep',3,2,true,'oneway_rm_anova_80_95_results';
 'Independent 2x2 interaction','fact2_ind',4,1,false,'twoway_interaction_independent_2x2_80_95_results';
 'Repeated 2x2 interaction','fact2_rep',4,1,true,'twoway_interaction_rm_2x2_80_95_results';
 'Independent 2x2x2 interaction','fact3_ind',8,1,false,'threeway_interaction_independent_2x2x2_80_95_results';
 'Repeated 2x2x2 interaction','fact3_rep',8,1,true,'threeway_interaction_rm_2x2x2_80_95_results'};
parts={};z=1.644853626951473;
for j=1:size(spec,1)
    code=spec{j,2};G=spec{j,3};k=spec{j,4};rm=spec{j,5};
    isT=startsWith(code,'t_');
    R=load(fullfile(projectRoot,spec{j,6},'FULL_results_80_95.mat'),'C','minObserved','safeObserved');
    C=R.C;n=C.nGrid(:)';edges=C.observedBinEdges(:)';
    t=find(abs(C.targets-.95)<1e-10);assert(isscalar(t),'Missing 95%% target.');
    if startsWith(code,'one_'),minN=R.safeObserved(:,:,t);else,minN=R.minObserved(:,:,t);end
    critical=C.critical(:,C.initialIndex);
    if isT,critical=critical.^2;end
    assert(size(critical,1)==12 && size(minN,2)==12);
    dist={'normal','t3','lognormal'};
    if strcmp(code,'one_ind'),dist{end+1}='variance9';end
    if strcmp(code,'one_rep'),dist{end+1}='sphericity55';end
    for di=1:numel(dist)
        name=dist{di};seed=20261029+13*sum(double(code))+7*sum(double(name));
        rng(seed,'twister');count=zeros(1,12);batch=240;
        for offset=1:batch:nNull
            b=min(batch,nNull-offset+1);
            [F,obs]=null_data(code,G,k,rm,name,n,b);
            bins=discretize(obs,edges);
            assert(all(isfinite(bins(:))),'Effect outside calibration bins.');
            for s=1:12
                m=minN(:,s);m=m(bins);
                qualifies=(F>=critical(s,:)) & isfinite(m) & (n>=m);
                count(s)=count(s)+sum(any(qualifies,2));
            end
        end
        p=count(:)/nNull;
        up=(p+z^2/(2*nNull)+z*sqrt(p.*(1-p)/nNull+z^2/(4*nNull^2)))/(1+z^2/nNull);
        fam=[repmat({'p'},4,1);repmat({'BF-matched'},4,1);repmat({'BF-reference'},4,1)];
        parts{end+1}=table(repmat(spec(j,1),12,1),repmat({code},12,1), ...
            repmat({name},12,1),(1:12)',C.names(:),fam,C.cut(:), ...
            repmat(nNull,12,1),count(:),100*p,100*up,up<.05, ...
            'VariableNames',{'design','code','distribution','criterion_index','criterion','family', ...
            'threshold_value','n_null','n_false_stops','FPR_pct','Wilson_one_sided95_upper_pct','passes_5pct'}); %#ok<AGROW>
        fprintf('%s / %s: p<.05 %.3f%%; p<.001 %.3f%%\n',spec{j,1},name,100*p(1),100*p(3));
    end
end
results=vertcat(parts{:});
out=fullfile(projectRoot,'focused_robustness_results');
if ~exist(out,'dir'),mkdir(out);end
writetable(results,fullfile(out,'focused_all_thresholds_robustness_results.csv'));
draw_figure(results,spec,out);
end

function [F,obs]=null_data(code,G,k,rm,dist,n,b)
% For RM, generate orthogonal within-subject contrast scores directly.
% For independent factorial tests, use the normalized highest-order contrast.
% All observations are accumulated in the original sequential order.
L=numel(n);N=n(end);
if rm
    ss=zeros(b,L);er=zeros(b,L);
    scale=ones(1,k);
    if strcmp(dist,'sphericity55')
        e=.55;r=(1+sqrt(1-(2*e-1)^2))/(2*e-1);
        scale=sqrt(2*[1 r]/(1+r));
    end
    for j=1:k
        X=noise(dist,b,N)*scale(j);
        [s,q]=moments(X,n);
        ss=ss+s.^2./n;er=er+q-s.^2./n;
    end
    mse=max(er./(k*(n-1)),1e-12);F=(ss/k)./mse;
    if strcmp(code,'t_pair'),obs=sqrt(F./n);else,obs=sqrt(ss./(G*n.*mse));end
else
    grand=zeros(b,L);sumSquares=zeros(b,L);er=zeros(b,L);proj=zeros(b,L);
    scale=ones(1,G);if strcmp(dist,'variance9'),scale=[1 1 3];end
    for j=1:G
        X=noise(dist,b,N)*scale(j);
        [s,q]=moments(X,n);
        er=er+q-s.^2./n;grand=grand+s;sumSquares=sumSquares+s.^2;
        parity=sum(dec2bin(j-1)=='1');
        proj=proj+(-1)^parity*s/sqrt(G);
    end
    if k==G-1,ss=max((sumSquares-grand.^2/G)./n,0);
    else,ss=proj.^2./n;end
    mse=max(er./(G*(n-1)),1e-12);F=(ss/k)./mse;
    if strcmp(code,'t_ind'),obs=sqrt(2*F./n);else,obs=sqrt(ss./(G*n.*mse));end
end
end

function [s,q]=moments(X,n)
s=cumsum(X,2);q=cumsum(X.^2,2);s=s(:,n);q=q(:,n);
end

function X=noise(dist,b,n)
X=randn(b,n);
switch dist
 case 't3'
    X=X./sqrt(2*randg(1.5,b,n));
 case 'lognormal'
    X=(exp(X)-exp(.5))/sqrt((exp(1)-1)*exp(1));
end
end

function draw_figure(T,spec,out)
f=figure('Color','w','Position',[80 80 1500 850]);tl=tiledlayout(f,2,4,'TileSpacing','compact','Padding','compact');
dists={'normal','t3','lognormal','variance9','sphericity55'};cols=lines(5);
for j=1:size(spec,1)
    ax=nexttile(tl);hold(ax,'on');
    for d=1:numel(dists)
        ix=strcmp(T.code,spec{j,2}) & strcmp(T.distribution,dists{d});
        A=T(ix,:);if isempty(A),continue;end
        [x,o]=sort(A.criterion_index);A=A(o,:);y=A.FPR_pct;
        plot(ax,x,y,'-o','Color',cols(d,:),'MarkerFaceColor',cols(d,:),'DisplayName',dists{d},'LineWidth',1.5,'MarkerSize',4);
        bad=~A.passes_5pct;plot(ax,x(bad),y(bad),'o','Color',cols(d,:),'MarkerFaceColor','w','HandleVisibility','off');
    end
    yline(ax,5,'k:','HandleVisibility','off');xlim(ax,[.5 12.5]);
    set(ax,'XTick',1:12,'XTickLabel',{'p.05','p.01','p.001','p.0001','m1','m2','m3','m4','3','10','30','100'}, ...
        'XTickLabelRotation',55,'Box','off','TickDir','out','FontSize',9);
    title(ax,sprintf('(%c) %s',char(64+j),spec{j,1}));ylabel(ax,'Overall false-positive rate (%)');
    legend(ax,'Location','best','Box','off','FontSize',7);
end
exportgraphics(f,fullfile(out,'Figure_13_robustness.png'),'Resolution',300);
print(f,fullfile(out,'Figure_13_robustness.svg'),'-dsvg');
savefig(f,fullfile(out,'Figure_13_robustness.fig'));close(f);
end
