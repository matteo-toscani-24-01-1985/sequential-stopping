function threeway_interaction_independent_2x2x3_80_95(mode)
% Code developed by MT with support of the ChatGPT chat function for polishing.
% THREEWAY_INTERACTION_INDEPENDENT_2X2X3_80_95
% Balanced THREE-WAY independent-measures ANOVA, 2 x 2 x 3 factorial, interaction test.
% Primary test: A x B x C interaction (df1=2).
% Main and lower-order effects are nonzero nuisances in orthogonal subspaces; these analyses
% do NOT directly validate sequential stopping for the main-effect tests.
% Compare checkpoint-calibrated 80%% and 95%% evidence persistence,
% checking every one of the next 1000 participant additions.
% Separately validate actual sequential stopping under H0 and H1.
% Bayesian test: explicitly defined multivariate Zellner-Siow mixture-g
% prior for the omnibus fixed-effect contrasts; not the t-test JZS BF
% and not numerically interchangeable with all software ANOVA BFs.
%
% ASSUMPTIONS: independent normal observations, common residual variance across groups, equal group sizes.
% Interaction f_ABC is the RMS of interaction cell means divided by the
% interaction-contrast error SD (RM) or within-cell SD (independent).
% BF prior on orthogonal mean contrasts is explicitly set below.
%
% Run: threeway_interaction_independent_2x2x3_80_95
% Replot without Monte Carlo: threeway_interaction_independent_2x2x3_80_95('figures')
% Self-check without Monte Carlo: threeway_interaction_independent_2x2x3_80_95('check')
%
% PILOT: 50k assumed, 300k observed training, 200k H0, 20k H1 reps.
% IMPORTANT: FPR < 5%% is checked for the full stopping rule within
% the exact look schedule and horizon. 'Safe' tables screen H0 FPR ONLY.
% Persistence after the actual first stop is in VALIDATION_*_all.csv.

if nargin<1,mode='all';end
if strcmpi(mode,'figures')
 loaded=load(fullfile('threeway_interaction_independent_2x2x3_80_95_results','FULL_results_80_95.mat'));
 C=loaded.C;
 for t=1:C.T
  tag=pct_tag(C.targets(t));
  make_loglog_curves(C.effectGrid(:),loaded.minAssumed(:,:,t), ...
   loaded.minObserved(:,:,t),loaded.binCenter,C,'ALL_',tag, ...
   sprintf('%s persistence: all thresholds',tag));
  make_loglog_curves(C.effectGrid(:),loaded.safeAssumed(:,:,t), ...
   loaded.safeObserved(:,:,t),loaded.binCenter,C,'SAFE_',tag, ...
   sprintf('%s persistence: H0-FPR-screened',tag));
 end
 make_comparison_figure(C.effectGrid(:),loaded.minAssumed, ...
  loaded.minObserved,loaded.binCenter,C,'ALL');
 make_comparison_figure(C.effectGrid(:),loaded.safeAssumed, ...
  loaded.safeObserved,loaded.binCenter,C,'SAFE');
 fprintf('Figures regenerated in %s.\n',C.outDir);
 return
end
%% ---------- STUDY SETTINGS (change here) ------------------------------
C.outDir = 'threeway_interaction_independent_2x2x3_80_95_results';
C.targets = [0.80 0.95];
C.effectGrid = (exp(linspace(0,3,26))-1)/(exp(3)-1); % interaction f_ABC
C.nGrid = [4:2:40, 50:10:200, 220:20:1000];
C.followUp = 1000;             % 1000 NEW people PER GROUP, checked at every addition
C.nRep = 50000;               % pilot runs per true interaction f_ABC
C.nTraining = 300000;        % random-effect simulations to calibrate observed f
C.nValidateNull = 200000;     % independent true-null runs
C.nValidateH1 = 20000;       % per nonzero interaction effect
C.validationEffects = [0 .05 .10 .15 .20 .30 .40 .50 .80 1.0];
C.batchSize = 200;
C.minEligibleAssumed = 200;
C.minEligibleObserved = 100;
C.nullFractionTraining = .25;
C.positiveEffectRange = [.01 1.00];
C.positiveEffectDistribution = 'uniform';  % or 'loguniform'
C.observedBinEdges = [0:0.05:0.5, 0.6:0.1:1.0, 1.2,1.5,2,3,Inf];
C.pThresholds = [.05 .01 .001 .0001];
C.bfMatchedN50 = [];  % computed from this ANOVA BF at n=50
C.bfReference = [3 10 30 100];
C.priorScale = sqrt(2)/2;
C.quadPoints = 120;
C.groupCount = 12;  % 2 x 2 x 3 between-subject cells
C.design = 'between';
C.factorALevels = 2;
C.factorBLevels = 2;
C.factorCLevels = 3;
% Orthogonal factorial effects and the correct interaction subspace.
% Nuisance lower-order effects are nonzero, even when the tested interaction is absent.
C.mainFA = .30; C.mainFB = .25;
C.mainFC = .20; C.mainFAB = .18; C.mainFAC = .15; C.mainFBC = .12;
C.QA=orthonormal_zero_sum(2);
C.QB=orthonormal_zero_sum(2);
C.QC=orthonormal_zero_sum(3);
uA=ones(2,1)/sqrt(2); uB=ones(2,1)/sqrt(2);
uC=ones(3,1)/sqrt(3);
C.Qinteraction=kron(kron(C.QA,C.QB),C.QC);
C.patternA=sqrt(12)*kron(kron(C.QA(:,1),uB),uC);
C.patternB=sqrt(12)*kron(kron(uA,C.QB(:,1)),uC);
C.patternC=sqrt(12)*kron(kron(uA,uB),C.QC(:,1));
C.patternAB=sqrt(12)*kron(kron(C.QA(:,1),C.QB(:,1)),uC);
C.patternAC=sqrt(12)*kron(kron(C.QA(:,1),uB),C.QC(:,1));
C.patternBC=sqrt(12)*kron(kron(uA,C.QB(:,1)),C.QC(:,1));
C.patternABC=sqrt(12)*C.Qinteraction(:,1);
C.nuisancePatterns=[C.patternA C.patternB C.patternC C.patternAB C.patternAC C.patternBC];
C.nuisanceStrengths=[C.mainFA C.mainFB C.mainFC C.mainFAB C.mainFAC C.mainFBC];
assert(norm(C.Qinteraction'*C.Qinteraction-eye(size(C.Qinteraction,2)),'fro')<1e-12);
assert(norm(C.Qinteraction'*C.nuisancePatterns,'fro')<1e-11);
assert(norm(C.nuisancePatterns'*C.nuisancePatterns-C.groupCount*eye(size(C.nuisancePatterns,2)),'fro')<1e-10);
C.yAxisLabel = 'Minimum participants per factorial cell';
C.fprLimit = .05;
C.z = 1.644853626951473;    % ONE-SIDED 95% Wilson bound, for both targets
C.seedAssumed = 20261023;
C.seedTraining = 20261024;
C.seedValidation = 20261025;

assert(isequal(C.targets,[.80 .95]),'This script requires [0.80 0.95] targets.');
assert(issorted(C.nGrid) && numel(unique(C.nGrid))==numel(C.nGrid));
assert(C.nRep>=C.minEligibleAssumed && C.nTraining>=C.minEligibleObserved);
assert(C.followUp>0 && C.nGrid(1)>=3 && C.batchSize>0);
assert(C.groupCount==12 && C.factorALevels==2 && C.factorBLevels==2 && C.factorCLevels==3, ...
 'This study requires balanced 2 x 2 x 3 factorial cells.');
if ~exist(C.outDir,'dir'),mkdir(C.outDir);end

%% ---------- PRECOMPUTE ANOVA F AND BAYES FACTOR BOUNDARIES -------
C.df1=(C.factorALevels-1)*(C.factorBLevels-1)*(C.factorCLevels-1);
C.K=numel(C.nGrid);C.A=numel(C.effectGrid);
C.B=numel(C.observedBinEdges)-1;
C.nStart=C.nGrid(1);
C.nEnd=C.nGrid(end)+C.followUp;
C.nFull=C.nStart:C.nEnd;
C.initialIndex=C.nGrid-C.nStart+1;
C.followIndex=C.nGrid+C.followUp-C.nStart+1;
C.df2=anova_denominator_df(C.nFull,C);
C.pCritical=anova_p_critical(C.nFull,C.pThresholds,C);
assert(ismember(50,C.nFull),'n=50 required for BF-to-p mapping.');
[zq,wq]=halfnormal_nodes(C.quadPoints);
n50=50;
F50=anova_p_critical(n50,C.pThresholds,C);
C.bfMatchedN50=zsbf_anova(F50,n50,C,zq,wq);
assert(all(isfinite(C.bfMatchedN50)) && ...
 all(diff(C.bfMatchedN50)>0) && all(C.bfMatchedN50>0), ...
 'BF mapping at n=50 must be positive, finite and ordered.');
C.cut=[C.pThresholds C.bfMatchedN50 C.bfReference];
C.S=numel(C.cut);C.T=numel(C.targets);
C.names=cell(1,C.S);C.shortNames=cell(1,C.S);
for s=1:C.S
 if s<=numel(C.pThresholds)
  C.names{s}=sprintf('p < %.5g',C.cut(s));tag='p';
 elseif s<=2*numel(C.pThresholds)
  C.names{s}=sprintf('BF10 >= %.6g (n50 matching)',C.cut(s));tag='BF50';
 else
  C.names{s}=sprintf('BF10 >= %g (reference)',C.cut(s));tag='BFref';
 end
 C.shortNames{s}=mk_label(tag,C.cut(s));
end
C.coreIDs=[1:numel(C.pThresholds), ...
 2*numel(C.pThresholds)+(1:numel(C.bfReference))];
if strcmpi(mode,'check')
 verify_anova_implementation(C);
 fprintf('Design check passed. Factorial cells=%d; interaction DF1=%d; DF2 at n=50=%d.\n', ...
 C.groupCount,C.df1,anova_denominator_df(50,C));
 return
end
fprintf('Computing omnibus F critical values and mixture-g BF boundaries ...\n');
bfCritical=zsbf_anova_critical_F(C.nFull, ...
 [C.bfMatchedN50 C.bfReference],C,zq,wq);
C.critical=[C.pCritical;bfCritical];
verify_anova_implementation(C);
writetable(table(C.pThresholds(:),C.bfMatchedN50(:), ...
 'VariableNames',{'p_threshold','BF10_at_n50'}), ...
 fullfile(C.outDir,'BF_p_mapping_at_n50.csv'));

%% ---------- STAGE 1: ASSUMED TRUE f -------------------------------
assumedCountsFile=fullfile(C.outDir,'CHECKPOINT_assumed_counts.mat');
if exist(assumedCountsFile,'file')
 R=load(assumedCountsFile);
 assert(isequaln(R.calibrationSettings,assumed_settings(C)), ...
  'Assumed checkpoint mismatches settings. Rename old result directory.');
 initialA=R.initialA;persistA=R.persistA;endpointA=R.endpointA;
 completedA=R.completedA;
 rng(R.rngState);
 fprintf('Resuming assumed-effect counts: %d / %d effects.\n',completedA,C.A);
else
 rng(C.seedAssumed,'twister');
 initialA=zeros(C.K,C.S,C.A);
 persistA=zeros(C.K,C.S,C.A);
 endpointA=zeros(C.K,C.S,C.A);
 completedA=0;
end

for a=completedA+1:C.A
 trueF=C.effectGrid(a);
 for offset=1:C.batchSize:C.nRep
  b=min(C.batchSize,C.nRep-offset+1);
  [Fstat,~]=simulate_trajectory(b,C.nEnd,C.nFull,trueF*ones(b,1),C);
  for s=1:C.S
   meets=bsxfun(@ge,Fstat,C.critical(s,:));
   failures=cumsum(~meets,2);
   atN=meets(:,C.initialIndex);
   always=atN & failures(:,C.followIndex)==failures(:,C.initialIndex);
   ending=atN & meets(:,C.followIndex);
   initialA(:,s,a)=initialA(:,s,a)+sum(atN,1)';
   persistA(:,s,a)=persistA(:,s,a)+sum(always,1)';
   endpointA(:,s,a)=endpointA(:,s,a)+sum(ending,1)';
  end
 end
 completedA=a;
 calibrationSettings=assumed_settings(C);rngState=rng;
 save(assumedCountsFile,'initialA','persistA','endpointA', ...
  'completedA','calibrationSettings','rngState');
 fprintf('Assumed effect %2d/%d, f_ABC=%.3f completed (%d replications).\n', ...
 a,C.A,trueF,C.nRep);
end

rateA=persistA./max(initialA,1);
lowerA=wilson_lower(persistA,max(initialA,1),C.z);
rateA(initialA<C.minEligibleAssumed)=NaN;
lowerA(initialA<C.minEligibleAssumed)=NaN;

% K x S x A x target: each checkpoint must be individually validated.
allowAssumed=false(C.K,C.S,C.A,C.T);
minAssumed=NaN(C.A,C.S,C.T);
minAssumedEmp=NaN(C.A,C.S,C.T);
for t=1:C.T
 allowAssumed(:,:,:,t)=lowerA>=C.targets(t);
 for a=1:C.A
  for s=1:C.S
   ix=find(allowAssumed(:,s,a,t),1,'first');
   if ~isempty(ix),minAssumed(a,s,t)=C.nGrid(ix);end
   ix=find(rateA(:,s,a)>=C.targets(t),1,'first');
   if ~isempty(ix),minAssumedEmp(a,s,t)=C.nGrid(ix);end
  end
 end
 targetTag=pct_tag(C.targets(t));
 writetable(make_wide_table(C.effectGrid(:),minAssumed(:,:,t),'assumed_true_fABC',C.shortNames), ...
 fullfile(C.outDir,['ASSUMED_minimum_N_' targetTag '.csv']));
end

% Raw checkpoint estimates are common to both targets.
rawN=C.K*C.S*C.A;
aD=zeros(rawN,1);aN=zeros(rawN,1);aS=cell(rawN,1);
aCut=zeros(rawN,1);aEligible=zeros(rawN,1);aPersist=zeros(rawN,1);
aRate=zeros(rawN,1);aLower=zeros(rawN,1);p=0;
for a=1:C.A
 for s=1:C.S
  for k=1:C.K
   p=p+1;aD(p)=C.effectGrid(a);aN(p)=C.nGrid(k);
   aS{p}=C.names{s};aCut(p)=C.cut(s);
   aEligible(p)=initialA(k,s,a);aPersist(p)=persistA(k,s,a);
   aRate(p)=rateA(k,s,a);aLower(p)=lowerA(k,s,a);
  end
 end
end
assumedDetails=table(aD,aN,aS,aCut,aEligible,aPersist,aRate,aLower, ...
 'VariableNames',{'true_fABC','n_per_group','criterion','threshold', ...
 'eligible_at_N','persisted_all_next_1000','conditional_persistence', ...
 'one_sided_95_Wilson_lower'});
writetable(assumedDetails,fullfile(C.outDir,'ASSUMED_checkpoint_diagnostics.csv'));

%% ---------- STAGE 2: OBSERVED f CALIBRATION ---------------------------
trainFile=fullfile(C.outDir,'CHECKPOINT_observed_counts.mat');
if exist(trainFile,'file')
 R=load(trainFile);
 assert(isequaln(R.trainingSettings,training_settings(C)), ...
  'Observed checkpoint mismatches settings. Rename old result directory.');
 eligibleO=R.eligibleO;persistO=R.persistO;endpointO=R.endpointO;
 fprintf('Reusing observed-effect training counts (%d trajectories).\n',C.nTraining);
else
 rng(C.seedTraining,'twister');
 eligibleO=zeros(C.K,C.B,C.S);persistO=zeros(C.K,C.B,C.S);
 endpointO=zeros(C.K,C.B,C.S);
 for offset=1:C.batchSize:C.nTraining
  b=min(C.batchSize,C.nTraining-offset+1);
  trueF=draw_training_effects(b,C.nullFractionTraining, ...
   C.positiveEffectRange,C.positiveEffectDistribution);
  [Fstat,obsF]=simulate_trajectory(b,C.nEnd,C.nFull,trueF,C);
  binIndex=discretize(obsF(:,C.initialIndex),C.observedBinEdges);
  assert(all(isfinite(binIndex(:))), 'Observed effect outside bin edges.');
  binLinear=bsxfun(@plus,binIndex,(0:C.K-1)*C.B);
  for s=1:C.S
   meets=bsxfun(@ge,Fstat,C.critical(s,:));
   failures=cumsum(~meets,2);
   atN=meets(:,C.initialIndex);
   always=atN & failures(:,C.followIndex)==failures(:,C.initialIndex);
   ending=atN & meets(:,C.followIndex);
   eligibleO(:,:,s)=eligibleO(:,:,s)+ ...
    reshape(accumarray(binLinear(atN),1,[C.B*C.K,1]),C.B,C.K)';
   persistO(:,:,s)=persistO(:,:,s)+ ...
    reshape(accumarray(binLinear(always),1,[C.B*C.K,1]),C.B,C.K)';
   endpointO(:,:,s)=endpointO(:,:,s)+ ...
    reshape(accumarray(binLinear(ending),1,[C.B*C.K,1]),C.B,C.K)';
  end
  if mod(ceil(offset/C.batchSize),max(1,ceil(C.nTraining/C.batchSize/10)))==0
   fprintf('Observed training: %d / %d.\n',min(offset+b-1,C.nTraining),C.nTraining);
  end
 end
 trainingSettings=training_settings(C);
 save(trainFile,'eligibleO','persistO','endpointO','trainingSettings');
end

rateO=persistO./max(eligibleO,1);
lowerO=wilson_lower(persistO,max(eligibleO,1),C.z);
rateO(eligibleO<C.minEligibleObserved)=NaN;
lowerO(eligibleO<C.minEligibleObserved)=NaN;
allowObserved=false(C.K,C.B,C.S,C.T);
minObserved=NaN(C.B,C.S,C.T);
minObservedEmp=NaN(C.B,C.S,C.T);
for t=1:C.T
 allowObserved(:,:,:,t)=lowerO>=C.targets(t);
 for s=1:C.S
  for b=1:C.B
   ix=find(allowObserved(:,b,s,t),1,'first');
   if ~isempty(ix),minObserved(b,s,t)=C.nGrid(ix);end
   ix=find(rateO(:,b,s)>=C.targets(t),1,'first');
   if ~isempty(ix),minObservedEmp(b,s,t)=C.nGrid(ix);end
  end
 end
end
% 95% is necessarily more demanding than 80% on identical calibration data.
assumedNested=(minAssumed(:,:,1)<=minAssumed(:,:,2)) | isnan(minAssumed(:,:,2));
observedNested=(minObserved(:,:,1)<=minObserved(:,:,2)) | isnan(minObserved(:,:,2));
assert(all(assumedNested(:)),'Assumed 80%% N unexpectedly exceeds assumed 95%% N.');
assert(all(observedNested(:)),'Observed 80%% N unexpectedly exceeds observed 95%% N.');
binLabels=cell(C.B,1);binCenter=NaN(C.B,1);
for b=1:C.B
 if isinf(C.observedBinEdges(b+1))
  binLabels{b}=sprintf('[%.2f, Inf)',C.observedBinEdges(b));
 else
  binLabels{b}=sprintf('[%.2f, %.2f)',C.observedBinEdges(b), ...
   C.observedBinEdges(b+1));
  binCenter(b)=mean(C.observedBinEdges(b:b+1));
 end
end
for t=1:C.T
 targetTag=pct_tag(C.targets(t));
 writetable(make_wide_table(binLabels,minObserved(:,:,t), ...
 'observed_fABC_bin',C.shortNames), ...
 fullfile(C.outDir,['OBSERVED_minimum_N_' targetTag '.csv']));
end

%% ---------- STAGE 3: HELD-OUT STOPPING VALIDATION -----------------------
% Counts are checkpointed BEFORE any table or plot export.
% If MATLAB stops during final output, rerunning will reuse these counts.
E=numel(C.validationEffects);S=C.S;T=C.T;A=C.A;
validationSettings={C.effectGrid,C.nGrid,C.followUp,C.nValidateNull, ...
 C.nValidateH1,C.validationEffects,C.seedValidation,C.design, ...
 C.groupCount,C.df1,C.nuisanceStrengths,C.Qinteraction, ...
 C.pThresholds,C.bfMatchedN50,C.bfReference,C.priorScale, ...
 C.quadPoints,allowAssumed,allowObserved};
validationCountsFile=fullfile(C.outDir,'CHECKPOINT_validation_counts.mat');
if exist(validationCountsFile,'file')
 R=load(validationCountsFile);
 assert(isequaln(R.validationSettings,validationSettings), ...
  'Validation checkpoint mismatches settings. Rename old results folder.');
 countObserved=R.countObserved;countPersistentO=R.countPersistentO;
 meanNSumO=R.meanNSumO;countAssumed=R.countAssumed;
 countPersistentA=R.countPersistentA;meanNSumA=R.meanNSumA;
 countNaive=R.countNaive;nRuns=R.nRuns;
 fprintf('Reusing saved independent H0/H1 validation counts.\n');
else
 rng(C.seedValidation,'twister');
countObserved=zeros(E,S,T);countPersistentO=zeros(E,S,T);
meanNSumO=zeros(E,S,T);
countAssumed=zeros(E,S,A,T);countPersistentA=zeros(E,S,A,T);
meanNSumA=zeros(E,S,A,T);
countNaive=zeros(E,S);
nRuns=zeros(E,1);

for e=1:E
 fTrue=C.validationEffects(e);
 if fTrue==0,reps=C.nValidateNull;else,reps=C.nValidateH1;end
 nRuns(e)=reps;
 for offset=1:C.batchSize:reps
  bSize=min(C.batchSize,reps-offset+1);
  [Fstat,obsF]=simulate_trajectory(bSize,C.nEnd,C.nFull, ...
   fTrue*ones(bSize,1),C);
  binIndex=discretize(obsF(:,C.initialIndex),C.observedBinEdges);
  rr=repmat(1:C.K,bSize,1);
  gridLinear=sub2ind([C.K,C.B],rr,binIndex);
  for s=1:S
   passesFull=bsxfun(@ge,Fstat,C.critical(s,:));
   crosses=passesFull(:,C.initialIndex);
   countNaive(e,s)=countNaive(e,s)+sum(any(crosses,2));
   failureCum=cumsum(~passesFull,2);
   for t=1:T
    % Rule 1: observed ANOVA f bin is determined at each checkpoint.
    allow=allowObserved(:,:,s,t);
    qualifies=crosses & allow(gridLinear);
    [hitO,firstO]=max(qualifies,[],2);
    hitO=logical(hitO);
    countObserved(e,s,t)=countObserved(e,s,t)+sum(hitO);
    stops=C.nGrid(end)*ones(bSize,1);
    if any(hitO)
     firstLook=firstO(hitO);
     stopRows=find(hitO);
     stops(hitO)=C.nGrid(firstLook);
     countPersistentO(e,s,t)=countPersistentO(e,s,t)+ ...
      count_followup_survivors(failureCum,stopRows,firstLook, ...
       C.initialIndex,C.followIndex);
    end
    meanNSumO(e,s,t)=meanNSumO(e,s,t)+sum(stops);

    % Rule 2: use each prespecified ASSUMED effect, not observed d.
    permitted=reshape(allowAssumed(:,s,:,t),[1 C.K A]);
    qualifiesA=bsxfun(@and,reshape(crosses,[bSize C.K 1]),permitted);
    [hit3,first3]=max(qualifiesA,[],2);
    hitMat=reshape(logical(hit3),[bSize A]);
    firstMat=reshape(first3,[bSize A]);
    countAssumed(e,s,:,t)=reshape(countAssumed(e,s,:,t),[1 1 A]) + ...
      reshape(sum(hitMat,1),[1 1 A]);
    stopMat=C.nGrid(end)*ones(bSize,A);
    if any(hitMat(:))
     stopMat(hitMat)=C.nGrid(firstMat(hitMat));
     [stopRows,assumptionIds]=find(hitMat);
     lin=sub2ind([bSize A],stopRows,assumptionIds);
     firstLooks=firstMat(lin);
     survivors=followup_survivors(failureCum,stopRows,firstLooks, ...
      C.initialIndex,C.followIndex);
     counts=accumarray(assumptionIds(:),double(survivors(:)),[A 1],@sum,0);
     countPersistentA(e,s,:,t)=reshape(countPersistentA(e,s,:,t),[1 1 A]) + ...
      reshape(counts,[1 1 A]);
    end
    meanNSumA(e,s,:,t)=reshape(meanNSumA(e,s,:,t),[1 1 A]) + ...
     reshape(sum(stopMat,1),[1 1 A]);
   end
  end
 end
 fprintf('Validation actual interaction f_ABC=%.2f, %d trajectories (80%% and 95%%).\n',fTrue,reps);
end

% Cache numerical validation BEFORE formatting CSVs and figures.
save(validationCountsFile,'validationSettings','countObserved', ...
 'countPersistentO','meanNSumO','countAssumed','countPersistentA', ...
 'meanNSumA','countNaive','nRuns');
end

%% ---------- STAGE 4: VALIDATION SUMMARIES + PAPER TABLES ---------------
idx0=find(C.validationEffects==0,1);
assert(~isempty(idx0),'Validation H0 is required.');
obsNested=countObserved(:,:,1)>=countObserved(:,:,2);
assNested=countAssumed(:,:,:,1)>=countAssumed(:,:,:,2);
assert(all(obsNested(:)), ...
 '80%% rule cannot stop less often than 95%% rule on matched experiments.');
assert(all(assNested(:)), ...
 '80%% assumed rule cannot stop less often than 95%% rule.');

% Full validation CSV: observed effect stopping rules for both targets.
V=E*S*T;vvD=zeros(V,1);vvTarget=zeros(V,1);vvCriterion=cell(V,1);
vvThreshold=zeros(V,1);vvFPR=zeros(V,1);vvUpper=zeros(V,1);
vvPower=zeros(V,1);vvN=zeros(V,1);vvPersist=NaN(V,1);
vvNaive=zeros(V,1);vvNrun=zeros(V,1);row=0;
for t=1:T
 for e=1:E
  for s=1:S
   row=row+1;vvD(row)=C.validationEffects(e);vvTarget(row)=C.targets(t);
   vvCriterion{row}=C.names{s};vvThreshold(row)=C.cut(s);
   vvNrun(row)=nRuns(e);
   vvPower(row)=countObserved(e,s,t)/nRuns(e);
   vvNaive(row)=countNaive(e,s)/nRuns(e);
   vvN(row)=meanNSumO(e,s,t)/nRuns(e);
   if countObserved(e,s,t)>0
    vvPersist(row)=countPersistentO(e,s,t)/countObserved(e,s,t);
   end
   if e==idx0
    vvFPR(row)=vvPower(row);
    vvUpper(row)=wilson_upper(countObserved(e,s,t),nRuns(e),C.z);
   else
    vvFPR(row)=NaN;vvUpper(row)=NaN;
   end
  end
 end
end
obsValidation=table(vvTarget,vvD,vvCriterion,vvThreshold,vvNrun,vvPower, ...
 vvNaive,vvN,vvPersist,vvFPR,vvUpper, ...
 'VariableNames',{'persistence_target','actual_true_fABC','criterion', ...
 'threshold','n_experiments','probability_stops_for_effect', ...
 'naive_first_crossing_rate','mean_N_censored_at_max', ...
 'actual_persistence_given_first_stop','overall_H0_FPR','H0_one_sided95_upper_FPR'});
writetable(obsValidation,fullfile(C.outDir,'VALIDATION_observed_all.csv'));
writetable(obsValidation(obsValidation.actual_true_fABC==0,:), ...
 fullfile(C.outDir,'VALIDATION_observed_H0.csv'));

% Validation of EVERY assumed effect rule (including deliberately wrong assumptions).
W=E*S*A*T;aaTarget=zeros(W,1);aaAssumed=zeros(W,1);
aaActual=zeros(W,1);aaCrit=cell(W,1);aaThreshold=zeros(W,1);
aaPower=zeros(W,1);aaPersist=NaN(W,1);aaMeanN=zeros(W,1);
aaFPR=NaN(W,1);aaUpper=NaN(W,1);row=0;
for t=1:T
 for a=1:A
  for e=1:E
   for s=1:S
    row=row+1;
    aaTarget(row)=C.targets(t);aaAssumed(row)=C.effectGrid(a);
    aaActual(row)=C.validationEffects(e);aaCrit{row}=C.names{s};
    aaThreshold(row)=C.cut(s);
    aaPower(row)=countAssumed(e,s,a,t)/nRuns(e);
    aaMeanN(row)=meanNSumA(e,s,a,t)/nRuns(e);
    if countAssumed(e,s,a,t)>0
     aaPersist(row)=countPersistentA(e,s,a,t)/countAssumed(e,s,a,t);
    end
    if e==idx0
     aaFPR(row)=aaPower(row);
     aaUpper(row)=wilson_upper(countAssumed(e,s,a,t),nRuns(e),C.z);
    end
   end
  end
 end
end
assumedValidation=table(aaTarget,aaAssumed,aaActual,aaCrit,aaThreshold, ...
 aaPower,aaMeanN,aaPersist,aaFPR,aaUpper, ...
 'VariableNames',{'persistence_target','assumed_true_fABC','actual_true_fABC', ...
 'criterion','threshold','probability_stops_for_effect', ...
 'mean_N_censored_at_max','actual_persistence_given_first_stop', ...
 'overall_H0_FPR','H0_one_sided95_upper_FPR'});
writetable(assumedValidation,fullfile(C.outDir,'VALIDATION_assumed_all.csv'));
writetable(assumedValidation(assumedValidation.actual_true_fABC==0,:), ...
 fullfile(C.outDir,'VALIDATION_assumed_H0.csv'));

% Paper table 1: each assumed true d and evidence criterion has separate
% N_80 and N_95 columns. Suppress column if its *own* overall H0 FPR
% one-sided upper CI >= 5%. This does NOT enforce persistence after the
% first adaptive stop; that is transparently reported in validation CSVs.
safeAssumed=NaN(A,S,T);safeObserved=NaN(C.B,S,T);
fprAssumed=zeros(A,S,T);upperAssumed=zeros(A,S,T);
fprObserved=zeros(S,T);upperObserved=zeros(S,T);
for t=1:T
 for s=1:S
  fprObserved(s,t)=countObserved(idx0,s,t)/nRuns(idx0);
  upperObserved(s,t)=wilson_upper(countObserved(idx0,s,t),nRuns(idx0),C.z);
  if upperObserved(s,t)<C.fprLimit
   safeObserved(:,s,t)=minObserved(:,s,t);
  end
  for a=1:A
   fprAssumed(a,s,t)=countAssumed(idx0,s,a,t)/nRuns(idx0);
   upperAssumed(a,s,t)=wilson_upper(countAssumed(idx0,s,a,t),nRuns(idx0),C.z);
   if upperAssumed(a,s,t)<C.fprLimit
    safeAssumed(a,s,t)=minAssumed(a,s,t);
   end
  end
 end
 targetTag=pct_tag(C.targets(t));
 writetable(make_wide_table(C.effectGrid(:),safeAssumed(:,:,t), ...
 'assumed_true_fABC',C.shortNames), ...
 fullfile(C.outDir,['PAPER_assumed_safe_' targetTag '_WIDE.csv']));
 writetable(make_wide_table(binLabels,safeObserved(:,:,t), ...
 'observed_fABC_bin',C.shortNames), ...
 fullfile(C.outDir,['PAPER_observed_safe_' targetTag '_WIDE.csv']));
end

% Combined manuscript long tables; each row has MIN N for BOTH targets,
% including target-specific null FPR. Empty NaN means not demonstrated or
% did not pass the independent H0 FPR screen.
L=A*S;assD=zeros(L,1);assCrit=cell(L,1);assCut=zeros(L,1);
assN80=NaN(L,1);assN95=NaN(L,1);
assF80=zeros(L,1);assF95=zeros(L,1);
assU80=zeros(L,1);assU95=zeros(L,1);q=0;
for a=1:A
 for s=1:S
  q=q+1;assD(q)=C.effectGrid(a);assCrit{q}=C.names{s};assCut(q)=C.cut(s);
  assN80(q)=safeAssumed(a,s,1);assN95(q)=safeAssumed(a,s,2);
  assF80(q)=fprAssumed(a,s,1);assF95(q)=fprAssumed(a,s,2);
  assU80(q)=upperAssumed(a,s,1);assU95(q)=upperAssumed(a,s,2);
 end
end
paperAssumed=table(assD,assCrit,assCut,assN80,assN95,assF80,assF95,assU80,assU95, ...
 'VariableNames',{'assumed_true_fABC','criterion','threshold', ...
 'min_N_80pct','min_N_95pct', ...
 'overall_H0_FPR_80','overall_H0_FPR_95', ...
 'H0_upper95_80','H0_upper95_95'});
% Paper safe table removes rows for which NEITHER target yields a valid N.
paperAssumed=paperAssumed(isfinite(paperAssumed.min_N_80pct) | ...
 isfinite(paperAssumed.min_N_95pct),:);
writetable(paperAssumed,fullfile(C.outDir,'PAPER_ASSUMED_80_AND_95.csv'));

L=C.B*S;obsBin=cell(L,1);obsCrit=cell(L,1);obsCut=zeros(L,1);
obsN80=NaN(L,1);obsN95=NaN(L,1);
obsF80=zeros(L,1);obsF95=zeros(L,1);
obsU80=zeros(L,1);obsU95=zeros(L,1);q=0;
for b=1:C.B
 for s=1:S
  q=q+1;obsBin{q}=binLabels{b};obsCrit{q}=C.names{s};obsCut(q)=C.cut(s);
  obsN80(q)=safeObserved(b,s,1);obsN95(q)=safeObserved(b,s,2);
  obsF80(q)=fprObserved(s,1);obsF95(q)=fprObserved(s,2);
  obsU80(q)=upperObserved(s,1);obsU95(q)=upperObserved(s,2);
 end
end
paperObserved=table(obsBin,obsCrit,obsCut,obsN80,obsN95,obsF80,obsF95,obsU80,obsU95, ...
 'VariableNames',{'observed_fABC_bin','criterion','threshold', ...
 'min_N_80pct','min_N_95pct', ...
 'overall_H0_FPR_80','overall_H0_FPR_95', ...
 'H0_upper95_80','H0_upper95_95'});
paperObserved=paperObserved(isfinite(paperObserved.min_N_80pct) | ...
 isfinite(paperObserved.min_N_95pct),:);
writetable(paperObserved,fullfile(C.outDir,'PAPER_OBSERVED_80_AND_95.csv'));

%% ---------- STAGE 5: LOG-LOG PLOTS WITH NUMERIC TICKS -------------------
for t=1:T
 tag=pct_tag(C.targets(t));
 make_loglog_curves(C.effectGrid(:),minAssumed(:,:,t), ...
  minObserved(:,:,t),binCenter,C,'ALL_',tag, ...
  sprintf('%s persistence: all thresholds',tag));
 make_loglog_curves(C.effectGrid(:),safeAssumed(:,:,t), ...
  safeObserved(:,:,t),binCenter,C,'SAFE_',tag, ...
  sprintf('%s persistence: FPR-screened thresholds',tag));
end
% Focused comparison of the two targets, on same axes, for key thresholds.
make_comparison_figure(C.effectGrid(:),minAssumed,minObserved,binCenter,C, ...
 'ALL');
make_comparison_figure(C.effectGrid(:),safeAssumed,safeObserved,binCenter,C, ...
 'SAFE');

% Save sufficient numerical data to revisit and extend the paper.
save(fullfile(C.outDir,'FULL_results_80_95.mat'), ...
 'C','initialA','persistA','endpointA','eligibleO','persistO','endpointO', ...
 'minAssumed','minAssumedEmp','minObserved','minObservedEmp', ...
 'allowAssumed','allowObserved','countObserved','countPersistentO', ...
 'countAssumed','countPersistentA','nRuns','fprAssumed','fprObserved', ...
 'upperAssumed','upperObserved','safeAssumed','safeObserved','binCenter');

fprintf('\nDONE. Both targets evaluated on the SAME simulations.\n');
fprintf('Publication tables:\n %s\n %s\n', ...
 fullfile(C.outDir,'PAPER_ASSUMED_80_AND_95.csv'), ...
 fullfile(C.outDir,'PAPER_OBSERVED_80_AND_95.csv'));
fprintf('IMPORTANT: FPR screening does not guarantee actual post-stop\n');
fprintf('persistence. Inspect VALIDATION_*_all.csv separately.\n');
end

%% ================= LOCAL HELPER FUNCTIONS ===============================
function s=assumed_settings(C)
s={C.effectGrid,C.nGrid,C.followUp,C.nRep,C.seedAssumed, ...
 C.pThresholds,C.bfMatchedN50,C.bfReference,C.priorScale,C.quadPoints, ...
 C.design,C.groupCount,C.df1,C.nuisanceStrengths,C.Qinteraction};
end
function s=training_settings(C)
s={C.nGrid,C.followUp,C.nTraining,C.seedTraining,C.observedBinEdges, ...
 C.pThresholds,C.bfMatchedN50,C.bfReference,C.priorScale,C.quadPoints, ...
 C.nullFractionTraining,C.positiveEffectRange,C.positiveEffectDistribution, ...
 C.design,C.groupCount,C.df1,C.nuisanceStrengths,C.Qinteraction};
end
function tag=pct_tag(x)
tag=sprintf('P%02d',round(100*x));
end
function label=mk_label(prefix,x)
label=sprintf('%s_%0.5g',prefix,x);
label=strrep(label,'.','p');label=strrep(label,'-','m');
label=matlab.lang.makeValidName(label);
end
function out=make_wide_table(indexValues,mat,indexName,names)
out=table(indexValues(:),'VariableNames',{indexName});
for s=1:numel(names),out.(names{s})=mat(:,s);end
end
function Q=orthonormal_zero_sum(L)
% Deterministic Helmert basis, columns orthonormal and zero sum.
Q=zeros(L,L-1);
for j=1:L-1
 Q(1:j,j)=1/sqrt(j*(j+1));
 Q(j+1,j)=-j/sqrt(j*(j+1));
end
assert(norm(Q'*Q-eye(L-1),'fro')<1e-12);
assert(max(abs(sum(Q,1)))<1e-12);
end
function [Fstat,obsF]=simulate_trajectory(B,nEnd,nValues,trueF,C)
% Complete balanced Gaussian 2 x 2 x 3 factorial, F test for the highest-order
% interaction only. All lower-order factorial contrasts are included in
% the generating means and are orthogonal to the tested interaction.
% Error MS comes from variation WITHIN factorial cells, as in the full
% fixed-effects factorial model, not a collapsed one-way analysis.
G=C.groupCount;k=C.df1;N=numel(nValues);
projS=zeros(B,N,k);ssWithin=zeros(B,N);
muLower=C.nuisancePatterns*C.nuisanceStrengths(:);
for g=1:G
 mu=muLower(g)+trueF(:)*C.patternABC(g);
 X=bsxfun(@plus,randn(B,nEnd),mu);
 S=cumsum(X,2);Q=cumsum(X.^2,2);
 sg=S(:,nValues);qg=Q(:,nValues);
 ssWithin=ssWithin+qg-bsxfun(@rdivide,sg.^2,nValues);
 for j=1:k
  projS(:,:,j)=projS(:,:,j)+C.Qinteraction(g,j)*sg;
 end
end
ssTarget=sum(bsxfun(@rdivide,projS.^2,reshape(nValues,[1 N 1])),3);
ssTarget=max(ssTarget,0);ssWithin=max(ssWithin,realmin('double'));
df2=anova_denominator_df(nValues,C);
msError=bsxfun(@rdivide,ssWithin,df2);
Fstat=(ssTarget/k)./msError;
obsF=sqrt(bsxfun(@rdivide,ssTarget,G*nValues)./msError);
end
function trueF=draw_training_effects(n,pNull,range,dist)
trueF=zeros(n,1);sel=rand(n,1)>=pNull;k=sum(sel);
if strcmpi(dist,'uniform')
 trueF(sel)=range(1)+(range(2)-range(1))*rand(k,1);
elseif strcmpi(dist,'loguniform')
 trueF(sel)=exp(log(range(1))+(log(range(2))-log(range(1)))*rand(k,1));
else
 error('Distribution must be uniform or loguniform');
end
end
function result=count_followup_survivors(fails,rows,looks,iNow,iEnd)
result=sum(followup_survivors(fails,rows,looks,iNow,iEnd));
end
function survivors=followup_survivors(fails,rows,looks,iNow,iEnd)
rows=rows(:);looks=looks(:);
nowIdx=sub2ind(size(fails),rows,reshape(iNow(looks),[],1));
endIdx=sub2ind(size(fails),rows,reshape(iEnd(looks),[],1));
survivors=fails(nowIdx)==fails(endIdx);
end
function lo=wilson_lower(k,n,z)
p=k./n;
lo=(p+z^2./(2*n)-z*sqrt(p.*(1-p)./n+z^2./(4*n.^2)))./(1+z^2./n);
end
function hi=wilson_upper(k,n,z)
p=k./n;
hi=(p+z^2./(2*n)+z*sqrt(p.*(1-p)./n+z^2./(4*n.^2)))./(1+z^2./n);
end
function df2=anova_denominator_df(n,C)
if strcmp(C.design,'repeated')
 df2=C.df1*(n-1);
else
 df2=C.groupCount*(n-1);
end
end
function Fcrit=anova_p_critical(n,pThresholds,C)
df1=C.df1;
df2=anova_denominator_df(n,C);
Fcrit=zeros(numel(pThresholds),numel(n));
for i=1:numel(pThresholds)
 q=betaincinv(pThresholds(i),df2/2,df1/2);
 Fcrit(i,:)=(df2/df1).*(1./q-1);
end
end
function BF10=zsbf_anova(F,n,C,z,w)
% Bayes factor for the k-dimensional condition/group contrast hypothesis.
% Orthonormal contrasts have a common g variance relative to residual noise.
% g = nEff * r^2 / Z^2, Z ~ half-normal(0,1). Integrating over Z gives
% a Zellner-Siow mixture-g prior; the prior choice is part of this test.
% If between groups and G=2, nEff=n/2, matching the two-sample t prior.
% If repeated measures and G=2, nEff=n, matching paired one-sample prior.
F=F(:)';n=n(:)';
if isscalar(n),n=n+zeros(size(F));end
if isscalar(F),F=F+zeros(size(n));end
k=C.df1;df2=anova_denominator_df(n,C);
if strcmp(C.design,'repeated'),neff=n;else,neff=n/C.groupCount;end
h=bsxfun(@rdivide,z.^2,bsxfun(@plus,z.^2,neff*C.priorScale^2));
ratio=(k*F)./df2;
logTerm=(k/2)*log(h) + ...
 bsxfun(@times,(k+df2)/2, ...
 bsxfun(@minus,log1p(ratio),log1p(bsxfun(@times,h,ratio))));
% Stable log-sum-exp prevents overflow at extremely large F.
logWeight=log(max(w,realmin('double')));
terms=bsxfun(@plus,logTerm,logWeight);
mx=max(terms,[],1);
BF10=exp(mx).*sum(exp(bsxfun(@minus,terms,mx)),1);
end
function critical=zsbf_anova_critical_F(n,thresholds,C,z,w)
critical=zeros(numel(thresholds),numel(n));
for s=1:numel(thresholds)
 target=thresholds(s);lo=zeros(size(n));hi=20*ones(size(n));
 vals=zsbf_anova(hi,n,C,z,w);itr=0;
 while any(vals<target)
  bad=vals<target;hi(bad)=hi(bad)*2;
  vals=zsbf_anova(hi,n,C,z,w);
  itr=itr+1;
  assert(itr<30,'Could not bracket ANOVA BF threshold.');
 end
 for it=1:42
  mid=(lo+hi)/2;
  b=zsbf_anova(mid,n,C,z,w)<target;
  lo(b)=mid(b);hi(~b)=mid(~b);
 end
 critical(s,:)=(lo+hi)/2;
end
end
function verify_anova_implementation(C)
% Verify F critical tail probabilities and BF monotonicity.
ns=[4 10 50 100];
crit=anova_p_critical(ns,[.05 .01 .001],C);
for j=1:numel(ns)
 df2=anova_denominator_df(ns(j),C);
 q=df2./(df2+C.df1*crit(:,j));
 p=betainc(q,df2/2,C.df1/2);
 assert(max(abs(p-[.05;.01;.001]))<5e-9,'F critical quantiles are wrong.');
end
[z,w]=halfnormal_nodes(C.quadPoints);
testF=[0 1 3 10 30];
bf=zsbf_anova(testF,50,C,z,w);
assert(all(isfinite(bf)) && all(bf>0) && all(diff(bf)>0), ...
 'ANOVA Bayes factor is not a positive monotone function of F.');
assert(bf(1)<1, 'BF for F=0 should support the null.');
% Numerical invariance of highest-order interaction F to nuisance signals.
C0=C;C0.nuisanceStrengths=zeros(size(C.nuisanceStrengths));
rng(61431,'twister');
[F0,ef0]=simulate_trajectory(250,30,30,zeros(250,1),C0);
rng(61431,'twister');
[F1,ef1]=simulate_trajectory(250,30,30,zeros(250,1),C);
assert(max(abs(F0-F1))<2e-10 && max(abs(ef0-ef1))<2e-10, ...
 'Orthogonal highest-order interaction test was contaminated by lower-order effects.');
% Small independent numerical calibration of central-F null tail.
[Fsim,fSim]=simulate_trajectory(5000,30,30,zeros(5000,1),C);
Fcut=anova_p_critical(30,.05,C);
assert(abs(mean(Fsim>=Fcut)-.05)<.015, ...
 'Null F-statistic simulation disagrees with nominal 5%% tail.');
assert(max(abs(Fsim-(C.groupCount*30/C.df1)*fSim.^2))<1e-9, ...
 'F and observed Cohen f are algebraically inconsistent.');
end
function [z,w]=halfnormal_nodes(K)
k=(1:K-1)';off=k./sqrt(4*k.^2-1);
[V,D]=eig(diag(off,1)+diag(off,-1));
[nodes,idx]=sort(diag(D));
weights=2*(V(1,idx)').^2;
z=6*(nodes+1);z=z(:);
w=6*weights.*sqrt(2/pi).*exp(-z.^2/2);w=w(:);
end
function make_loglog_curves(assX,assN,obsN,obsX,C,prefix,tag,ttl)
fig=figure('Color','w','Position',[60 60 1720 1080]);
for panel=1:4
 ax=subplot(2,2,panel);hold(ax,'on');
 if panel<=2,xx=assX;mat=assN;else,xx=obsX;mat=obsN;end
 if mod(panel,2)==1
  ids=C.coreIDs(C.coreIDs<=numel(C.pThresholds));family='p-value thresholds';
 else
  ids=C.coreIDs(C.coreIDs>numel(C.pThresholds));family='Bayes-factor thresholds';
 end
 for z=1:numel(ids)
  s=ids(z);yy=mat(:,s);valid=isfinite(xx)&xx>0&isfinite(yy)&yy>0;
  if any(valid)
   yplot=yy;yplot(~valid)=NaN;
   plot(ax,xx,yplot,'o-','LineWidth',2.8,'MarkerSize',6, ...
    'DisplayName',C.names{s});
  end
 end
 set_log_numeric_ticks(C.nGrid(end),ax);
 apply_publication_style(ax);
 if panel<=2,type='Prespecified true f_ABC';else,type='Observed interaction f_ABC bin';end
 title(ax,[type ' - ' family],'FontSize',18,'FontWeight','bold');
 xlabel(ax,'ANOVA interaction effect size f_{AB}','FontSize',16,'FontWeight','bold');
 ylabel(ax,C.yAxisLabel,'FontSize',16,'FontWeight','bold');
 legend(ax,'Location','best','FontSize',11,'Box','off');
end
try
 sgtitle(sprintf('%s | %d additional observations per unit',ttl,C.followUp), ...
  'FontSize',20,'FontWeight','bold');
catch
end
out=fullfile(C.outDir,['FIGURE_' prefix tag '.png']);
print(fig,out,'-dpng','-r220');
try,savefig(fig,strrep(out,'.png','.fig'));catch,end
close(fig);
end
function make_comparison_figure(assX,assN,obsN,obsX,C,suffix)
fig=figure('Color','w','Position',[80 80 1500 700]);
pid=find(abs(C.cut-.001)<1e-12,1,'first');
bid=find(abs(C.cut-10)<1e-12,1,'last');
assert(~isempty(pid)&&~isempty(bid));
for p=1:2
 ax=subplot(1,2,p);hold(ax,'on');
 if p==1,xx=assX;N=assN;stype='Prespecified true f_ABC';
 else,xx=obsX;N=obsN;stype='Observed interaction f_ABC bin';end
 for t=1:C.T
  for j=1:2
   if j==1,s=pid;label='p < 0.001';else,s=bid;label='BF10 >= 10';end
   yy=N(:,s,t);valid=isfinite(xx)&xx>0&isfinite(yy)&yy>0;
   yy(~valid)=NaN;
   if t==1,ls='--';else,ls='-';end
   plot(ax,xx,yy,'LineStyle',ls,'LineWidth',3.2, ...
    'Marker','o','MarkerSize',7, ...
    'DisplayName',sprintf('%s (%s)',label,pct_tag(C.targets(t))));
  end
 end
 set_log_numeric_ticks(C.nGrid(end),ax);
 apply_publication_style(ax);
 title(ax,stype,'FontSize',19,'FontWeight','bold');
 xlabel(ax,'ANOVA interaction effect size f_{AB}','FontSize',17,'FontWeight','bold');
 ylabel(ax,C.yAxisLabel,'FontSize',17,'FontWeight','bold');
 legend(ax,'Location','best','FontSize',12,'Box','off');
end
try
 sgtitle(['80% versus 95% persistence - ' suffix], ...
  'FontSize',21,'FontWeight','bold');
catch
end
print(fig,fullfile(C.outDir,['FIGURE_compare_P80_P95_' suffix '.png']), ...
 '-dpng','-r220');
close(fig);
end
function set_log_numeric_ticks(maxN,ax)
set(ax,'XScale','log','YScale','log');
set(ax,'XTick',[.01 .02 .05 .1 .2 .3 .5 1 1.5 2]);
set(ax,'XTickLabel',{'0.01','0.02','0.05','0.1','0.2','0.3','0.5','1','1.5','2'});
set(ax,'YTick',[4 6 10 20 50 100 200 500 1000]);
set(ax,'YTickLabel',{'4','6','10','20','50','100','200','500','1000'});
xlim(ax,[.01 2]);ylim(ax,[4 maxN]);
end
function apply_publication_style(ax)
set(ax,'FontSize',15,'LineWidth',1.9,'Box','off', ...
 'TickDir','out','XMinorTick','off','YMinorTick','off');
grid(ax,'off');
end

