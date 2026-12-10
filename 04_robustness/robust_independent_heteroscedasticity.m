function robust_independent_heteroscedasticity(mode)
% Code developed by MT with support of the ChatGPT chat function for polishing.
% Classical one-way F vs Welch under equal/unequal variances and balanced/unbalanced N.
% Standalone study. Copy this file to your MATLAB working folder.
% Modes: 'pilot' (default), 'full', 'check' (fast structural test).
if nargin<1 || isempty(mode), mode='pilot'; end
C=struct();
C.name='robust_independent_heteroscedasticity';
C.design='independent';
C.K=3;
C.scenarios=[ ...
  struct('variances',[1 1 1],'ratios',[1 1 1],'robust',true,'distribution','normal','epsilon',1,'missingRate',0,'missingType','mcar','clusterSize',1,'icc',0,'name','equal_balanced') , ...
  struct('variances',[1 1 2],'ratios',[1 1 1],'robust',true,'distribution','normal','epsilon',1,'missingRate',0,'missingType','mcar','clusterSize',1,'icc',0,'name','variance2_balanced') , ...
  struct('variances',[1 1 4],'ratios',[1 1 1],'robust',true,'distribution','normal','epsilon',1,'missingRate',0,'missingType','mcar','clusterSize',1,'icc',0,'name','variance4_balanced') , ...
  struct('variances',[1 1 9],'ratios',[1 1 1],'robust',true,'distribution','normal','epsilon',1,'missingRate',0,'missingType','mcar','clusterSize',1,'icc',0,'name','variance9_balanced') , ...
  struct('variances',[4 1 1],'ratios',[0.5 1 1.5],'robust',true,'distribution','normal','epsilon',1,'missingRate',0,'missingType','mcar','clusterSize',1,'icc',0,'name','var4_small_highvariance') , ...
  struct('variances',[9 1 1],'ratios',[0.5 1 1.5],'robust',true,'distribution','normal','epsilon',1,'missingRate',0,'missingType','mcar','clusterSize',1,'icc',0,'name','var9_small_highvariance') , ...
  struct('variances',[1 1 9],'ratios',[0.5 1 1.5],'robust',true,'distribution','normal','epsilon',1,'missingRate',0,'missingType','mcar','clusterSize',1,'icc',0,'name','var9_large_highvariance') ...
];
robustness_core_local(C,mode);
end
function robustness_core_local(C,mode)
% Shared engine for ANOVA stopping-rule robustness studies.
% MATLAB R2020a+; base MATLAB only. Extract all package files together.
if nargin<2 || isempty(mode),mode='pilot';end
mode=lower(char(mode));
if ~ismember(mode,{'pilot','full','check'}),error('Mode: pilot, full, or check');end
verify_f_upper_dimensions(); % fail fast before training or file I/O
C.mode=mode;
C.grid=[4:2:40,50:10:200,220:20:1000];
C.nFull=4:2000;C.look=C.grid-3;C.next=C.grid+1000-3;
C.edges=[0:.05:.5,.6:.1:1,1.2,1.5,2,3,Inf];
C.B=numel(C.edges)-1;C.L=numel(C.grid);
C.target=[.8,.95];C.z=1.644853626951473;
C.criteria={'p05','p01','p001','BF10'};
C.alpha=[.05,.01,.001,NaN];
C.S=numel(C.criteria);C.T=2;
if strcmp(C.name,'robust_rm_missingness')
 C.criteria={'p05','p01','p001'}; C.alpha=[.05,.01,.001]; C.S=3;
end
C.batch=48;C.minEligible=40;
if strcmp(mode,'full')
 C.trainN=300000;C.nullN=200000;C.h1N=15000;
else
 C.trainN=30000;C.nullN=30000;C.h1N=3000;
end
C.h1Effects=[.1,.2,.3,.5];
if strcmp(mode,'check')
 C.trainN=192;C.nullN=384;C.h1N=96;C.minEligible=2;
end
if ~isfield(C,'K'),C.K=3;end
if ~isfield(C,'scenarios'),error('Missing scenarios');end
if ~isfield(C,'design'),error('Missing design');end
if ~isfield(C,'familywise'),C.familywise=false;end
if C.familywise
 C.criteria={'any_p05','any_bonf_p05','any_bonf_p01'};
 C.alpha=[.05,.05/C.m,.01/C.m];C.S=numel(C.criteria);
end
% Separate pilot and full folders so incompatible calibration isn't reused.
C.outDir=[C.name '_' mode '_results'];
if ~exist(C.outDir,'dir'),mkdir(C.outDir);end
% Bin labels must exist before read_baseline uses them to match CSV rows.
C.binLabels=cell(C.B,1);
for i=1:C.B
 if isinf(C.edges(i+1)),C.binLabels{i}=sprintf('[%.2f, Inf)',C.edges(i));
 else,C.binLabels{i}=sprintf('[%.2f, %.2f)',C.edges(i),C.edges(i+1));end
end
if ~C.familywise
 C.baseline=read_baseline(C);
else
 C.baseline=NaN(C.B,C.S,C.T);
end
if ~C.familywise
 % Precompute exactly the normal-model BF threshold used by source studies.
 C.bfCut=bf_critical(C.nFull,C.K,C.design,10);
end
fprintf('\nStudy: %s | %s | %d training, %d H0 repetitions\n', ...
 C.name,mode,C.trainN,C.nullN);
V=cell(0,13);P=cell(0,5);
for si=1:numel(C.scenarios)
 sc=C.scenarios(si);
 fprintf('Scenario %d/%d: %s\n',si,numel(C.scenarios),sc.name);
 if C.familywise
  methods={'naive_any','calibrated_any'};
 else
  methods={'original_classic','recal_classic'};
  if isfield(sc,'robust')&&sc.robust
   methods=[methods,{'original_robust','recal_robust'}];
  end
 end
 % Scenario-specific, independently held-out training and validation.
 rng(31000+si+19*C.K,'twister');
 trainFile=fullfile(C.outDir,['checkpoint_' sc.name '.mat']);
 if exist(trainFile,'file') && ~strcmp(mode,'check')
   cp=load(trainFile);assert(isequal(cp.settings,settings_key(C,sc)), ...
      'Checkpoint settings differ. Delete/rename study folder.');
   calibrated=cp.calibrated;
 else
   calibrated=train_scenario(C,sc,methods);
   if ~strcmp(mode,'check')
    settings=settings_key(C,sc);save(trainFile,'calibrated','settings','-v7.3');
   end
 end
 for mi=1:numel(methods)
  met=methods{mi};
  for s=1:C.S
   if contains(met,'robust') && strcmp(C.criteria{s},'BF10'),continue;end
   for t=1:2
    if startsWith(met,'original')
      nvals=C.baseline(:,s,t);
    elseif startsWith(met,'recal')||strcmp(met,'calibrated_any')
      nvals=calibrated(:,s,t,mi);
    elseif strcmp(met,'naive_any')
      nvals=4*ones(C.B,1);
    else
      nvals=calibrated(:,s,t,mi);
    end
    P(end+1,:)={sc.name,met,C.criteria{s},C.target(t),nvals(:)'}; %#ok<AGROW>
   end
  end
 end
 % Validation trajectories are distinct from training trajectories.
 rng(79000+si+101*C.K,'twister');
 for e=1:numel([0 C.h1Effects])
  effs=[0 C.h1Effects]; f=effs(e);
  reps=C.h1N;if e==1,reps=C.nullN;end
  stopCount=zeros(numel(methods),C.S,2);
  persistCount=zeros(numel(methods),C.S,2);
  naiveCount=zeros(numel(methods),C.S,2);
  wrongCount=zeros(numel(methods),C.S,2);
  sumN=zeros(numel(methods),C.S,2);
  for offset=1:C.batch:reps
   nb=min(C.batch,reps-offset+1);
   dat=simulate_data(C,sc,nb,f,false);
   [tests,bins]=prepare_tests(C,sc,dat);
   for mi=1:numel(methods)
    met=methods{mi};
    for s=1:C.S
     if contains(met,'robust') && strcmp(C.criteria{s},'BF10'),continue;end
     modeTest='classic';if contains(met,'robust'),modeTest='robust';end
     tr=tests.(modeTest){s};
     crossing=tr.pass(:,C.look);
     naiveCount(mi,s,:)=naiveCount(mi,s,:)+sum(any(crossing,2));
     for t=1:2
      if startsWith(met,'original')
       minN=C.baseline(:,s,t);
      elseif startsWith(met,'recal')||strcmp(met,'calibrated_any')
       minN=calibrated(:,s,t,mi);
      else
       minN=4*ones(C.B,1);
      end
      [stop,atN,sel]=first_stop(C,crossing,bins,minN,tr.winner);
      stopCount(mi,s,t)=stopCount(mi,s,t)+sum(stop);
      if C.familywise
       if f==0,wrongCount(mi,s,t)=wrongCount(mi,s,t)+sum(stop);
       else,wrongCount(mi,s,t)=wrongCount(mi,s,t)+sum(stop & sel~=C.m);end
      end
      persistCount(mi,s,t)=persistCount(mi,s,t)+count_survive(C,tr,stop,atN,sel);
      stopNs=1000*ones(nb,1);stopNs(stop)=C.grid(atN(stop));
      sumN(mi,s,t)=sumN(mi,s,t)+sum(stopNs);
     end
    end
   end
  end
  for mi=1:numel(methods)
   for s=1:C.S
    if contains(methods{mi},'robust') && strcmp(C.criteria{s},'BF10'),continue;end
    for t=1:2
     c=stopCount(mi,s,t);p=c/reps;
     V(end+1,:)={sc.name,methods{mi},C.criteria{s},C.target(t),f,reps, ...
      c,p,wilson_upper(c,reps,C.z),naiveCount(mi,s,t)/reps, ...
      sumN(mi,s,t)/reps,persistCount(mi,s,t)/max(c,1), ...
      wrongCount(mi,s,t)/reps}; %#ok<AGROW>
    end
   end
  end
 end
 fprintf('  scenario complete\n');
end
% Save CSV data in tidy, paper-ready long format.
Vtab=cell2table(V,'VariableNames',{'scenario','method','criterion','target', ...
 'true_f','n_simulations','n_stops','stop_rate','H0_upper95_if_null', ...
 'naive_rate','mean_N_censored','persistence_given_stop', ...
 'false_target_stop_rate'});
writetable(Vtab,fullfile(C.outDir,'VALIDATION_all.csv'));
Vnull=Vtab(Vtab.true_f==0,:);
pass=Vnull.H0_upper95_if_null<.05;
Vnull.passes_FPR_5pct=pass;
writetable(Vnull,fullfile(C.outDir,'PAPER_false_positives.csv'));
% One row per observed-effect bin and rule: no file-name collisions.
PR=cell(0,6);
for p=1:size(P,1)
 for bi=1:C.B
  PR(end+1,:)={P{p,1},P{p,2},P{p,3},P{p,4},C.binLabels{bi},pvalue_at(P{p,5},bi)}; %#ok<AGROW>
 end
end
Ptab=cell2table(PR,'VariableNames',{'scenario','method','criterion','target','observed_f_bin','min_N'});
writetable(Ptab,fullfile(C.outDir,'PAPER_minimum_N.csv'));
write_figures(C,Vnull,Vtab);
save(fullfile(C.outDir,'RUN_SETTINGS.mat'),'C','-v7.3');
fprintf('Saved %s\n',C.outDir);
end

function val=settings_key(C,sc)
val={C.K,C.design,C.grid,C.edges,C.trainN,C.nullN,C.h1N, ...
 C.familywise,C.criteria,C.target,sc};
end

function baseline=read_baseline(C)
baseline=NaN(C.B,C.S,2);
if strcmp(C.design,'independent')
 folder=sprintf('oneway_independent_anova%s_80_95_results', ...
    choose_suffix(C.K));
else
 folder=sprintf('oneway_rm_anova%s_80_95_results',choose_suffix(C.K));
end
if C.K==3
 if strcmp(C.design,'independent'),folder='oneway_independent_anova_80_95_results';
 else,folder='oneway_rm_anova_80_95_results';end
end
if isfield(C,'baselineDir'),folder=C.baselineDir;end
for t=1:2
 file=fullfile(folder,sprintf('OBSERVED_minimum_N_P%d.csv',round(100*C.target(t))));
 if ~exist(file,'file')
  if strcmp(C.mode,'check')
   warning('Baseline table missing in smoke-test mode: %s',file);
   continue;
  end
  error('Missing original calibration table: %s. Place original ANOVA results folder in MATLAB working directory.',file);
 end
 T=readtable(file,'VariableNamingRule','preserve','TextType','string');
 if ismember('observed_f_bin',T.Properties.VariableNames)
  labels=T.('observed_f_bin');
 elseif ismember('observed_fAB_bin',T.Properties.VariableNames)
  labels=T.('observed_fAB_bin');
 else
  error('Unrecognized observed effect column in baseline CSV: %s',file);
 end
 cols={'p_0p05','p_0p01','p_0p001','BFref_10'};
 for b=1:C.B
  row=find(strcmp(string(labels),string(C.binLabels{b})),1);
  if isempty(row),continue;end
  for s=1:C.S
   if ismember(cols{s},T.Properties.VariableNames)
    values=T.(cols{s}); x=values(row); if isnumeric(x),baseline(b,s,t)=x;
    else,baseline(b,s,t)=str2double(string(x));end
   else
    error('Missing evidence column %s in %s',cols{s},file);
   end
  end
 end
end
end
function s=choose_suffix(K)
if K==3,s='';else,s=sprintf('_%dlevels',K);end
end

function calibrated=train_scenario(C,sc,methods)
calibrated=NaN(C.B,C.S,2,numel(methods));
elig=zeros(C.L,C.B,C.S,numel(methods));
surv=zeros(C.L,C.B,C.S,numel(methods));
for offset=1:C.batch:C.trainN
 n=min(C.batch,C.trainN-offset+1);
 nullMask=rand(n,1)<.25;
 tf=.01+.99*rand(n,1);tf(nullMask)=0;
 dat=simulate_data(C,sc,n,tf,true);
 [tests,bins]=prepare_tests(C,sc,dat);
 for mi=1:numel(methods)
  met=methods{mi};
  modeTest='classic';if contains(met,'robust'),modeTest='robust';end
  for s=1:C.S
   if contains(met,'robust') && strcmp(C.criteria{s},'BF10'),continue;end
   tr=tests.(modeTest){s};
   passing=tr.pass(:,C.look);
   survived=survival_matrix(C,tr);
   idx=repmat(1:C.L,n,1)+C.L*(bins-1);
   good=passing & bins>0;
   elig(:,:,s,mi)=elig(:,:,s,mi)+reshape(accumarray(idx(good),1,[C.L*C.B,1]),[C.L,C.B]);
   eligiblePersist=good & survived;
   surv(:,:,s,mi)=surv(:,:,s,mi)+reshape(accumarray(idx(eligiblePersist),1,[C.L*C.B,1]),[C.L,C.B]);
  end
 end
end
for mi=1:numel(methods)
 for s=1:C.S
  lower=wilson_lower(surv(:,:,s,mi),max(elig(:,:,s,mi),1),C.z);
  lower(elig(:,:,s,mi)<C.minEligible)=NaN;
  for t=1:2
   for bi=1:C.B
    ix=find(lower(:,bi)>=C.target(t),1,'first');
    if ~isempty(ix),calibrated(bi,s,t,mi)=C.grid(ix);end
   end
  end
 end
end
end

function [tests,bins]=prepare_tests(C,sc,dat)
if ~C.familywise
 n=size(dat.Fclassic,1); %#ok<NASGU>
 tests.classic=cell(C.S,1);
 for s=1:C.S
  if s==4
   tests.classic{s}=struct('pass',dat.Fclassic>=reshape(C.bfCut,1,[]), ...
    'winner',[]);
  else
   tests.classic{s}=struct('pass',dat.pclassic<C.alpha(s),'winner',[]);
  end
 end
 tests.robust=cell(C.S,1);
 if isfield(dat,'probust')
  for s=1:C.S
   if s<4,tests.robust{s}=struct('pass',dat.probust<C.alpha(s),'winner',[]);
   else,tests.robust{s}=struct('pass',false(size(dat.Fclassic)),'winner',[]);end % robust BF NOT defined
  end
 end
 bins=bin_index(C,dat.obsf(:,C.look));
else
 tests.classic=cell(C.S,1);
 for s=1:C.S
  passmat=dat.pEffects<C.alpha(s);
  [~,win]=min(dat.pEffects,[],3);
  tests.classic{s}=struct('pass',any(passmat,3),'winner',win, ...
   'effect_pass',passmat);
 end
 tests.robust=tests.classic;
 bins=bin_index(C,dat.maxf(:,C.look));
end
end
function bins=bin_index(C,x)
bins=discretize(x,C.edges);
bins(isnan(bins))=C.B;
end

function alive=survival_matrix(C,tr)
n=size(tr.pass,1);alive=false(n,C.L);
if ~isfield(tr,'effect_pass')
 fails=cumsum(~tr.pass,2);
 alive=tr.pass(:,C.look) & fails(:,C.next)==fails(:,C.look);
else
 for e=1:size(tr.effect_pass,3)
  pass=tr.effect_pass(:,:,e);
  fail=cumsum(~pass,2);
  survive=pass(:,C.look)&fail(:,C.next)==fail(:,C.look);
  alive=alive | (survive & tr.winner(:,C.look)==e);
 end
end
end
function [hit,first,winner]=first_stop(C,cross,bins,minN,win)
nb=size(cross,1);
permitted=NaN(nb,C.L);
for l=1:C.L
 permitted(:,l)=minN(bins(:,l));
end
ok=cross & bsxfun(@ge,C.grid,permitted);
[hit,first]=max(ok,[],2);hit=logical(hit);
winner=ones(nb,1);
if ~isempty(win)
 rows=find(hit);if ~isempty(rows)
  winner(rows)=win(sub2ind(size(win),rows,first(rows)));
 end
end
end
function c=count_survive(C,tr,hit,first,winner)
rows=find(hit);if isempty(rows),c=0;return;end
if ~isfield(tr,'effect_pass')
 fails=cumsum(~tr.pass,2);
 now=sub2ind(size(fails),rows,reshape(C.look(first(rows)),[],1));
 later=sub2ind(size(fails),rows,reshape(C.next(first(rows)),[],1));
 c=sum(fails(now)==fails(later));
else
 c=0;
 for e=1:size(tr.effect_pass,3)
  select=rows(winner(rows)==e);
  if isempty(select),continue;end
  fails=cumsum(~tr.effect_pass(:,:,e),2);
  a=sub2ind(size(fails),select,reshape(C.look(first(select)),[],1));
  b=sub2ind(size(fails),select,reshape(C.next(first(select)),[],1));
  c=c+sum(fails(a)==fails(b));
 end
end
end

function dat=simulate_data(C,sc,nb,effect,isTraining)
if nargin<5,isTraining=false;end
if isscalar(effect),effect=repmat(effect,nb,1);end
effect=effect(:);
if C.familywise
 dat=simulate_factorial(C,sc,nb,effect,isTraining);
elseif strcmp(C.design,'independent')
 dat=simulate_independent(C,sc,nb,effect);
else
 dat=simulate_repeated(C,sc,nb,effect);
end
end
function dat=simulate_independent(C,sc,nb,effect)
G=C.K;N=numel(C.nFull);last=C.nFull(end);
pattern=linspace(-1,1,G);pattern=pattern-mean(pattern);
pattern=pattern/sqrt(mean(pattern.^2));
rr=ones(1,G);if isfield(sc,'ratios'),rr=sc.ratios;end
vv=ones(1,G);if isfield(sc,'variances'),vv=sc.variances;end
sumS=zeros(nb,N);sumSS=zeros(nb,N);ssWithin=zeros(nb,N);
sumN=zeros(1,N);W=zeros(nb,N);Wmean=zeros(nb,N);Wmean2=zeros(nb,N);welchA=zeros(nb,N);
if isfield(sc,'clusterSize'),m=sc.clusterSize;else,m=1;end
if isfield(sc,'icc'),icc=sc.icc;else,icc=0;end
clusterS=zeros(nb,N);clusterQ=zeros(nb,N);clusterN=zeros(1,N);
for g=1:G
 counts=max(3,floor(C.nFull*rr(g)));
 ng=counts(end);
 if icc>0
  nCl=ceil(ng/m);clusterZ=randn(nb,nCl);
  Z=repelem(clusterZ,1,m);Z=Z(:,1:ng);
  X=sqrt(icc)*Z+sqrt(1-icc)*randn(nb,ng);
 else
  X=sample_noise(sc,nb,ng);
 end
 X=bsxfun(@plus,sqrt(vv(g))*X,effect*pattern(g));
 s=cumsum(X,2);q=cumsum(X.^2,2);
 S=s(:,counts);Q=q(:,counts);
 ngMat=reshape(counts,1,[]);
 V=max((Q-bsxfun(@rdivide,S.^2,ngMat))./reshape(counts-1,1,[]),1e-8);
 M=bsxfun(@rdivide,S,ngMat);
 sumS=sumS+S;sumSS=sumSS+bsxfun(@rdivide,S.^2,ngMat);
 ssWithin=ssWithin+Q-bsxfun(@rdivide,S.^2,ngMat);
 sumN=sumN+counts;
 w=bsxfun(@rdivide,ngMat,V);
 W=W+w;Wmean=Wmean+w.*M;Wmean2=Wmean2+w.*(M.^2);
 welchA=welchA+1./reshape(counts-1,1,[]); %#ok<NASGU>
 if icc>0
  cc=floor(counts/m);cc=max(1,cc);
  clX=reshape(X(:,1:(floor(ng/m)*m)),nb,m,[]);
  clMeans=reshape(mean(clX,2),nb,[]);
  cs=cumsum(clMeans,2);cq=cumsum(clMeans.^2,2);
  cgS=cs(:,cc);cgQ=cq(:,cc);
  clusterS=clusterS+cgS;
  clusterQ=clusterQ+cgQ;
  clusterN=clusterN+cc;
  if g==1,clusterWithin=zeros(nb,N);clusterBetween=zeros(nb,N);end
  clusterBetween=clusterBetween+bsxfun(@rdivide,cgS.^2,reshape(cc,1,[]));
  clusterWithin=clusterWithin+cgQ-bsxfun(@rdivide,cgS.^2,reshape(cc,1,[]));
 end
 if g==1
  wCache=zeros(nb,N,G);cntCache=zeros(G,N);
 end
 wCache(:,:,g)=w;cntCache(g,:)=counts;
end
SSB=max(sumSS-bsxfun(@rdivide,sumS.^2,sumN),0);
MS=max(bsxfun(@rdivide,ssWithin,reshape(sumN-G,1,[])),realmin);
F=(SSB/(G-1))./MS;
dat.Fclassic=F;
dat.obsf=sqrt(bsxfun(@rdivide,SSB,reshape(sumN,1,[]))./MS);
dat.pclassic=f_upper(F,(G-1),reshape(sumN-G,1,[]));
if isfield(sc,'robust')&&sc.robust
 if icc>0
  csb=max(clusterBetween-bsxfun(@rdivide,clusterS.^2,clusterN),0);
  cms=max(bsxfun(@rdivide,clusterWithin,reshape(clusterN-G,1,[])),realmin);
  cf=(csb/(G-1))./cms;
  dat.probust=f_upper(cf,G-1,reshape(clusterN-G,1,[]));
  dat.probust(:,clusterN<2*G)=1;
 else
  muW=Wmean./W;
  num=max(Wmean2-W.*muW.^2,0)/(G-1);
  A=zeros(nb,N);
  for g=1:G
   ug=wCache(:,:,g)./W;
   A=A+bsxfun(@rdivide,(1-ug).^2,reshape(cntCache(g,:)-1,1,[]));
  end
  correction=1+2*(G-2)/(G^2-1)*A;
  df2=(G^2-1)./(3*A);
  dat.probust=f_upper(num./correction,G-1,df2);
 end
end
end
function dat=simulate_repeated(C,sc,nb,effect)
k=C.K-1;N=numel(C.nFull);nFull=reshape(C.nFull,1,[]);
Xcell=cell(1,k);
if isfield(sc,'epsilon')
 lam=epsilon_eigenvalues(k,sc.epsilon);
else,lam=ones(1,k);end
for j=1:k
 X=sample_noise(sc,nb,C.nFull(end))*sqrt(lam(j));
 if j==1,X=bsxfun(@plus,X,sqrt(C.K)*effect);end
 Xcell{j}=X;
end
isMissing=isfield(sc,'missingRate')&&sc.missingRate>0;
if isMissing
 if strcmp(sc.missingType,'mnar')
  % Outcome-dependent complete-case selection (not ignorability).
  th=sqrt(2)*erfinv(1-2*sc.missingRate);
  included=Xcell{1}<=th;
 else
  included=rand(nb,C.nFull(end))>=sc.missingRate;
 end
 nGood=cumsum(included,2);nUse=max(nGood(:,C.nFull),2);
else
 nUse=repmat(nFull,nb,1);
end
SSB=zeros(nb,N);SSE=zeros(nb,N); sums=cell(k,1);
for j=1:k
 X=Xcell{j};if isMissing,X=X.*included;end
 S=cumsum(X,2);Q=cumsum(X.^2,2);
 sj=S(:,C.nFull);qj=Q(:,C.nFull);
 muTerm=sj.^2./nUse;
 SSB=SSB+muTerm;SSE=SSE+qj-muTerm;
 sums{j}=S;
end
SSE=max(SSE,realmin);
MS=SSE./(k*(nUse-1));
F=(SSB/k)./MS;
if isMissing
 bad=nUse<4;F(bad)=0;
end
dat.Fclassic=F;
dat.pclassic=f_upper(F,k,k*(nUse-1));
dat.obsf=sqrt(SSB./(C.K*nUse)./MS);
if isMissing,dat.obsf(nUse<4)=0;end
if isfield(sc,'robust')&&sc.robust
 if isfield(sc,'epsilon')
  % Sample Greenhouse-Geisser epsilon from contrast-score covariance.
  tr=zeros(nb,N);trSq=zeros(nb,N);
  for j=1:k
   sj=sums{j}(:,C.nFull);
   dj=(cumsum(Xcell{j}.^2,2));dj=dj(:,C.nFull);
   v=(dj-sj.^2./nFull)./reshape(C.nFull-1,1,[]);
   tr=tr+v;trSq=trSq+v.^2;
   for l=1:j-1
    sl=sums{l}(:,C.nFull);
    xy=cumsum(Xcell{j}.*Xcell{l},2);xy=xy(:,C.nFull);
    c=(xy-sj.*sl./nFull)./reshape(C.nFull-1,1,[]);
    trSq=trSq+2*c.^2;
   end
  end
  epsGG=max(1/k,min(1,tr.^2./(k*trSq)));
  dat.probust=f_upper(F,k*epsGG,k*(nUse-1).*epsGG);
 else
  % For MCAR complete-case testing, the conventional F has correct
  % fixed-look null behaviour; MNAR generally cannot be repaired by this.
  dat.probust=dat.pclassic;
 end
end
end
function X=sample_noise(sc,nb,n)
kind='normal';if isfield(sc,'distribution'),kind=sc.distribution;end
switch kind
 case 'normal',X=randn(nb,n);
 case 'skew_exp',X=-log(max(rand(nb,n),realmin))-1;
 case 'skew_lognormal'
  Z=exp(randn(nb,n));X=(Z-exp(.5))/sqrt((exp(1)-1)*exp(1));
 case 't3'
  Q=randn(nb,n).^2+randn(nb,n).^2+randn(nb,n).^2;
  X=randn(nb,n)./sqrt(Q); % standardized Student t_3: variance 1.
 case 'outliers'
  Z=randn(nb,n);idx=rand(nb,n)<.05;Z(idx)=5*randn(sum(idx(:)),1);
  X=Z/sqrt(.95+.05*25);
 otherwise,error('Unknown noise distribution %s',kind);
end
end
function lam=epsilon_eigenvalues(k,epsTarget)
assert(epsTarget>=1/k-1e-10&&epsTarget<=1,'Infeasible sphericity epsilon');
if epsTarget>=.999999,lam=ones(1,k);return;end
lo=1;hi=1e7;
for j=1:70
 mid=(lo+hi)/2;ep=(mid+k-1)^2/(k*(mid^2+k-1));
 if ep>epsTarget,lo=mid;else,hi=mid;end
end
lam=[(lo+hi)/2,ones(1,k-1)];lam=lam/mean(lam);
end
function p=f_upper(F,df1,df2)
% betainc does not implicitly expand its array arguments on all MATLAB
% releases. Expand the scalar/row/vector denominator dfs to size(F) first.
F=max(F,0);
df1=max(bsxfun(@plus,df1,zeros(size(F))),1e-8);
df2=max(bsxfun(@plus,df2,zeros(size(F))),1e-8);
p=betainc(df2./(df2+df1.*F),df2/2,df1/2);
p(~isfinite(p))=1;
end

function verify_f_upper_dimensions()
% A deterministic 2x3 regression test covers classical, Welch and GG dfs.
F=[1 2 3;4 5 6]; d=[8 12 20];
p=f_upper(F,2,d);
dmat=repmat(d,size(F,1),1);
expected=(dmat./(dmat+2*F)).^(dmat/2); % F(2,df2) survival function.
assert(isequal(size(p),size(F)) && max(abs(p(:)-expected(:)))<1e-11, ...
 'F-tail calculation failed scalar/row degrees-of-freedom test.');
q=f_upper(F,[1 1.5 2;2 1.5 1],dmat);
assert(isequal(size(q),size(F)) && all(isfinite(q(:))) && ...
 all(q(:)>=0) && all(q(:)<=1), ...
 'F-tail calculation failed matrix degrees-of-freedom test.');
end
function lo=wilson_lower(k,n,z)
p=k./n;
lo=(p+z^2./(2*n)-z*sqrt(p.*(1-p)./n+z^2./(4*n.^2)))./(1+z^2./n);
end
function hi=wilson_upper(k,n,z)
p=k./n;
hi=(p+z^2./(2*n)+z*sqrt(p.*(1-p)./n+z^2./(4*n.^2)))./(1+z^2./n);
end
function critical=bf_critical(ns,G,design,threshold)
K=120;
k=(1:K-1)';off=k./sqrt(4*k.^2-1);
[V,D]=eig(diag(off,1)+diag(off,-1));[nodes,idx]=sort(diag(D));
weights=2*(V(1,idx)').^2;z=6*(nodes+1);z=z(:);
w=6*weights.*sqrt(2/pi).*exp(-z.^2/2);w=w(:);
neff=ns/G;if strcmp(design,'repeated'),neff=ns;end
kdim=G-1;df2=G*(ns-1);if strcmp(design,'repeated'),df2=kdim*(ns-1);end
lo=zeros(1,numel(ns));hi=10*ones(1,numel(ns));
for j=1:30
 bad=bf_value(hi,neff,kdim,df2,z,w)<threshold;
 if ~any(bad),break;end
 hi(bad)=hi(bad)*2;
end
for j=1:40
 mid=(lo+hi)/2;bad=bf_value(mid,neff,kdim,df2,z,w)<threshold;
 lo(bad)=mid(bad);hi(~bad)=mid(~bad);
end
critical=(lo+hi)/2;
end
function val=bf_value(F,neff,k,df2,z,w)
h=bsxfun(@rdivide,z.^2,bsxfun(@plus,z.^2,neff*.5));
ratio=k*F./df2;
logTerm=(k/2)*log(h)+bsxfun(@times,(k+df2)/2, ...
 bsxfun(@minus,log1p(ratio),log1p(bsxfun(@times,h,ratio))));
logW=log(max(w,realmin));terms=bsxfun(@plus,logTerm,logW);
mx=max(terms,[],1);val=exp(mx).*sum(exp(bsxfun(@minus,terms,mx)),1);
end

function write_figures(C,Vnull,Vall)
try
 for s=1:C.S
  crit=C.criteria{s};sel=strcmp(Vnull.criterion,crit)&Vnull.target==.95;
  T=Vnull(sel,:);
  if isempty(T),continue;end
  f=figure('Visible','off','Color','w','Position',[40 50 1450 820]);
  hold on;
  labs=unique(T.method,'stable');
  for i=1:numel(labs)
   ids=strcmp(T.method,labs{i});
   v=T.stop_rate(ids);
   plot(1:numel(v),v*100,'-o','LineWidth',3,'MarkerSize',8,'DisplayName',strrep(labs{i},'_',' '));
  end
  yline(5,'k--','LineWidth',2);
  set(gca,'XTick',1:numel(C.scenarios),'XTickLabel',strrep({C.scenarios.name},'_',' '));
  xtickangle(25);
  set(gca,'FontSize',17,'LineWidth',1.6,'Box','off','XGrid','off','YGrid','off');
  ylabel('Overall false-positive rate (%)');xlabel('Scenario index');
  title([strrep(C.name,'_',' ') ' | ' strrep(crit,'_',' ')]);
  legend('Location','best');
  exportgraphics(f,fullfile(C.outDir,['FIGURE_' crit '_P95.png']),'Resolution',170);
  close(f);
 end
catch ME
 warning('Figures failed (CSV results are saved): %s',ME.message);
end
end

function v=pvalue_at(x,i)
v=x(i);
end

function dat=simulate_factorial(C,sc,nb,effect,isTraining)
G=C.K;ns=C.nFull;N=numel(ns);
Q=cell(1,C.m);dim=zeros(1,C.m);
% Columns of each effect are the Kronecker products of normalized
% constant / Helmert contrasts, orthogonal for balanced designs.
for e=1:C.m
 Mat=1;
 for j=1:numel(C.levels)
  if bitget(e,j)
   H=helmert_contrasts(C.levels(j));
  else
   H=ones(C.levels(j),1)/sqrt(C.levels(j));
  end
  Mat=kron(Mat,H);
 end
 Q{e}=Mat;dim(e)=size(Mat,2);
end
Qt=[Q{:}];
which=ones(nb,1);
if isTraining,which=randi(C.m,nb,1);
else,which(:)=C.m;end
muContr=zeros(nb,G-1);
start=1;
for e=1:C.m
 ids=find(which==e);
 if ~isempty(ids),muContr(ids,start)=sqrt(G)*effect(ids);end
 start=start+dim(e);
end
Sfull=zeros(nb,N,G-1);Qfull=zeros(nb,N,G-1);
if strcmp(C.design,'independent')
 SSE=zeros(nb,N);
 for g=1:G
  means=muContr*Qt(g,:)';
  X=bsxfun(@plus,randn(nb,ns(end)),means);
  Ss=cumsum(X,2);Qs=cumsum(X.^2,2);
  sg=Ss(:,ns);qg=Qs(:,ns);
  SSE=SSE+qg-sg.^2./reshape(ns,1,[]);
  for j=1:(G-1)
   Sfull(:,:,j)=Sfull(:,:,j)+Qt(g,j)*sg;
  end
 end
 df2=G*(ns-1);
else
 for j=1:G-1
  X=bsxfun(@plus,randn(nb,ns(end)),muContr(:,j));
  Ss=cumsum(X,2);Qs=cumsum(X.^2,2);
  Sfull(:,:,j)=Ss(:,ns);
  Qfull(:,:,j)=Qs(:,ns);
 end
end
dat.pEffects=zeros(nb,N,C.m);
dat.maxf=zeros(nb,N);
pos=0;
for e=1:C.m
 k=dim(e);Ix=pos+(1:k);pos=pos+k;
 SSeff=zeros(nb,N);
 for ix=Ix
  SSeff=SSeff+Sfull(:,:,ix).^2./reshape(ns,1,[]);
 end
 if strcmp(C.design,'independent')
  ms=max(SSE./reshape(df2,1,[]),realmin);
  F=(SSeff/k)./ms;
  p=f_upper(F,k,reshape(df2,1,[]));
 else
  ssres=zeros(nb,N);
  for ix=Ix
   ssres=ssres+Qfull(:,:,ix)-Sfull(:,:,ix).^2./reshape(ns,1,[]);
  end
  ms=max(ssres./reshape(k*(ns-1),1,[]),realmin);
  F=(SSeff/k)./ms;
  p=f_upper(F,k,reshape(k*(ns-1),1,[]));
 end
 dat.pEffects(:,:,e)=p;
 fobs=sqrt(SSeff./(G*reshape(ns,1,[]).*ms));
 dat.maxf=max(dat.maxf,fobs);
end
end
function M=helmert_contrasts(n)
M=zeros(n,n-1);
for j=1:n-1
 M(1:j,j)=1/sqrt(j*(j+1));
 M(j+1,j)=-j/sqrt(j*(j+1));
end
end

