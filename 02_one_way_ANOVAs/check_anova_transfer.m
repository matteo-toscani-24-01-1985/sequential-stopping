function results = check_anova_transfer(projectRoot,nNull,ruleMode,includeBaseline)
% Code developed by MT with support of the ChatGPT chat function for polishing.
% CHECK_ANOVA_TRANSFER  Cross-design null validation of 3-level one-way ANOVA rules.
%   results = check_anova_transfer(pwd);                    % 200,000 / design
%   results = check_anova_transfer(pwd,1000);               % quick smoke test
%   results = check_anova_transfer(pwd,200000,'checkpoint'); % exact eligibility
%   results = check_anova_transfer(pwd,200000,'minimum',true); % add 3-level checks
%
% Default 'minimum' transfers the original calibrated sample-size rules:
%  retain the 3-level 95% persistence minimum N in each observed f bin;
%  at every scheduled look stop positively if N >= minimum N AND evidence passes.
%  Missing minima prohibit stopping. No calibration is rerun.
%  Four p thresholds, four original 3-level matched BF thresholds, and four
%  reference BF thresholds form the primary 12 rules per target design.
%  Four additional target-design-matched BF thresholds are sensitivity checks.
% 'checkpoint' instead loads original allowObserved masks (requires the two
%  3-level FULL_results_80_95.mat files); this mode uses only eligible looks.
%  The minimum-N rule is at least as permissive as that checkpoint mask.
% Reference assumptions: balanced Gaussian independent groups or spherical RM.
% No Statistics and Machine Learning Toolbox required. Uses RANDG for chi-square.
% Null validation only: does not establish transferred persistence or power.
% Fixed simulation seeds support reproducible Monte Carlo results.
% Outputs never overwrite original results.

if nargin<1 || isempty(projectRoot), projectRoot=pwd; end
if nargin<2 || isempty(nNull), nNull=200000; end
if nargin<3 || isempty(ruleMode), ruleMode='minimum'; end
if nargin<4 || isempty(includeBaseline), includeBaseline=false; end
validateattributes(nNull,{'numeric'},{'scalar','integer','positive','finite'});
ruleMode=validatestring(ruleMode,{'minimum','checkpoint'});
nGrid=[4:2:40,50:10:200,220:20:1000];
edges=[0:.05:.5,.6:.1:1,1.2,1.5,2,3,Inf];
pCuts=[.05 .01 .001 .0001]; refBF=[3 10 30 100];
folders={'oneway_independent_anova_80_95_results','oneway_rm_anova_80_95_results'};
labels={'independent','repeated'};
families=[repmat({'p'},1,4),repmat({'three_level_matched_BF'},1,4), ...
          repmat({'reference_BF'},1,4),repmat({'target_level_matched_BF'},1,4)];
[z,w]=halfnormal_nodes(120);
levels=[5 8]; if includeBaseline,levels=[3 levels];end
parts=cell(2*numel(levels),1); ii=0;
for design=1:2
    rm=(design==2); source=fullfile(projectRoot,folders{design});
    oldBF=exp(log_bf(p_critical(50,3,rm,pCuts)',50,3,rm,z,w));
    [mins,elig]=source_rules(source,rm,nGrid,edges,[pCuts oldBF refBF],ruleMode);
    % Sensitivity analysis: same 3-level sample-size requirements but BF
    % thresholds re-matched to p at N=50 in the target design.
    mins=[mins mins(:,5:8)]; elig=cat(3,elig,elig(:,:,5:8));
    for G=levels
        newBF=exp(log_bf(p_critical(50,G,rm,pCuts)',50,G,rm,z,w));
        cuts=[pCuts oldBF refBF newBF];
        crit=[p_critical(nGrid,G,rm,pCuts), ...
              bf_critical(nGrid,G,rm,cuts(5:end),z,w)];
        % Independent null trajectories; deterministic MATLAB seed per design.
        seed=20261210+G+100*rm;
        rng(seed,'twister');
        [count,naive]=simulate_null(G,rm,nNull,nGrid,edges,crit,elig);
        rate=count/nNull; upper=wilson_upper(count,nNull);
        ii=ii+1; S=numel(cuts);
        parts{ii}=table(repmat(labels(design),S,1),repmat(G,S,1), ...
            families(:),cuts(:),repmat(nNull,S,1),count(:),rate(:),upper(:), ...
            naive(:)/nNull,upper(:)<.05,repmat({ruleMode},S,1), ...
            repmat(seed,S,1),[true(12,1);false(4,1)], ...
            'VariableNames',{'design','levels','criterion_family','threshold', ...
            'n_null','false_positive_count','FPR','wilson_upper95','naive_FPR', ...
            'passes_5pct','rule_mode','seed','primary_rule'});
        fprintf('%s, %d levels: p < .05 FPR = %.4f%%, upper = %.4f%%; primary pass %d/12\n', ...
            labels{design},G,100*rate(1),100*upper(1),sum(upper(1:12)<.05));
    end
end
results=vertcat(parts{:});
out=fullfile(projectRoot,'anova_transfer_validation_matlab');
if ~exist(out,'dir'),mkdir(out);end
stem=sprintf('anova_transfer_null_%s_N%d_baseline%d',ruleMode,nNull,logical(includeBaseline));
writetable(results,fullfile(out,[stem '.csv']));
save(fullfile(out,[stem '.mat']),'results','nGrid','edges','pCuts','refBF','nNull','ruleMode','includeBaseline');
primary=results.primary_rule & results.levels~=3;
fprintf('Primary transfer rules passing the 5%% Wilson screen: %d/%d.\n', ...
    sum(results.passes_5pct(primary)),sum(primary));
fprintf('Saved %s\n',fullfile(out,[stem '.csv']));
end

function [mins,elig]=source_rules(source,rm,nGrid,edges,cuts,mode)
% Use regenerated calibration data, not embedded results.
file=fullfile(source,'FULL_results_80_95.mat');
assert(exist(file,'file')==2,'Run the three-level ANOVA calibration first: %s',file);
R=load(file,'C','allowObserved','minObserved'); C=R.C;
assert(isequal(C.nGrid(:),nGrid(:)) && isequal(C.observedBinEdges(:),edges(:)), ...
    'Saved calibration grid differs.');
assert(C.groupCount==3 && strcmp(C.design,'repeated')==rm,'Incorrect source design.');
assert(max(abs(C.cut(:)-cuts(:)))<1e-7*max(cuts),'Threshold order differs.');
t=find(abs(C.targets-.95)<1e-10);assert(isscalar(t),'Missing 95%% target.');
mins=R.minObserved(:,:,t); B=numel(edges)-1; K=numel(nGrid); S=numel(cuts);
assert(isequal(size(mins),[B S]),'Unexpected minimum-N table dimensions.');
assert(all(ismember(mins(isfinite(mins)),nGrid)),'Minimum N is not on the checkpoint grid.');
if strcmp(mode,'minimum')
    elig=reshape(nGrid,[K 1 1])>=reshape(mins,[1 B S]);
else
    elig=logical(R.allowObserved(:,:,:,t));
    assert(isequal(size(elig),[K B S]),'Unexpected checkpoint-mask dimensions.');
end
end

function [count,naive]=simulate_null(G,rm,nNull,nGrid,edges,crit,elig)
% Exact joint null distribution at the original checkpoints, using block
% normal sufficient statistics rather than allocating all individual data.
% Independent: G orthogonal coordinates, G-1 contrasts and grand mean.
% Repeated: G-1 orthonormal within-participant contrasts under sphericity.
% Each block sum and residual sum of squares are independent under normality.
k=G-1; d=G-double(rm); S=size(crit,2); K=numel(nGrid); B=numel(edges)-1;
count=zeros(1,S);naive=zeros(1,S);batchSize=10000;
for start=1:batchSize:nNull
    b=min(batchSize,nNull-start+1); sumX=zeros(b,d); W=zeros(b,1);
    stopped=false(b,S); crossed=false(b,S); prev=0;
    for j=1:K
        n=nGrid(j); m=n-prev; U=sqrt(m)*randn(b,d);
        if m>1,W=W+2*randg(d*(m-1)/2,b,1);end
        if prev>0
            W=W+sum((m*sumX-prev*U).^2,2)/(prev*m*n);
        end
        sumX=sumX+U;
        ssEffect=sum(sumX(:,1:k).^2,2)/n;
        F=(ssEffect/k)./(W/(d*(n-1)));
        observedF=sqrt(F*k/(G*n));
        bins=discretize(observedF,edges);
        assert(all(isfinite(bins)),'An observed effect was not assigned to a bin.');
        passes=F>=crit(j,:); crossed=crossed|passes;
        allowed=reshape(elig(j,:,:),B,S);
        stopped=stopped|(passes & allowed(bins,:));
        prev=n;
    end
    count=count+sum(stopped,1);naive=naive+sum(crossed,1);
end
end

function crit=p_critical(n,G,rm,p)
n=n(:); k=G-1;df2=(G-double(rm))*(n-1);
crit=zeros(numel(n),numel(p));
for j=1:numel(p)
    q=betaincinv(p(j)*ones(size(df2)),df2/2,k/2);
    crit(:,j)=(df2/k).*(1./q-1);
end
end

function crit=bf_critical(n,G,rm,cuts,z,w)
n=n(:)';crit=zeros(numel(n),numel(cuts));
for j=1:numel(cuts)
    target=log(cuts(j));lo=zeros(size(n));hi=20*ones(size(n));
    for iter=1:30
        bad=log_bf(hi,n,G,rm,z,w)<target;
        if ~any(bad),break;end
        hi(bad)=hi(bad)*2;
    end
    assert(all(log_bf(hi,n,G,rm,z,w)>=target),'BF root not bracketed.');
    for iter=1:42
        mid=(lo+hi)/2;bad=log_bf(mid,n,G,rm,z,w)<target;
        lo(bad)=mid(bad);hi(~bad)=mid(~bad);
    end
    crit(:,j)=((lo+hi)/2)';
end
end

function val=log_bf(F,n,G,rm,z,w)
% Original Zellner-Siow half-normal quadrature and r=sqrt(2)/2 prior.
F=F(:)';n=n(:)';if isscalar(n),n=n+zeros(size(F));end
k=G-1;df2=(G-double(rm))*(n-1);
if rm,neff=n;else,neff=n/G;end
h=z.^2./(z.^2+neff*.5); ratio=k*F./df2;
terms=log(max(w,realmin('double')))+(k/2)*log(h)+ ...
    ((k+df2)/2).*(log1p(ratio)-log1p(h.*ratio));
mx=max(terms,[],1);val=mx+log(sum(exp(terms-mx),1));
end

function [z,w]=halfnormal_nodes(K)
k=(1:K-1)';off=k./sqrt(4*k.^2-1);
[V,D]=eig(diag(off,1)+diag(off,-1));[nodes,idx]=sort(diag(D));
z=6*(nodes+1);z=z(:);weights=2*(V(1,idx)').^2;
w=6*weights.*sqrt(2/pi).*exp(-z.^2/2);w=w(:);
end

function upper=wilson_upper(count,n)
z=1.644853626951473;p=count/n;
upper=(p+z^2/(2*n)+z*sqrt(p.*(1-p)/n+z^2/(4*n^2)))/(1+z^2/n);
end
