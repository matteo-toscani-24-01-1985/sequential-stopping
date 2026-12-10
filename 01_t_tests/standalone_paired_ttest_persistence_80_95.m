function standalone_paired_ttest_persistence_80_95(mode)
% Code developed by MT with support of the ChatGPT chat function for polishing.
% STANDALONE_PAIRED_TTEST_PERSISTENCE_80_95
% Reproducible paired-samples t-test study (equivalently one-sample t-test on within-participant differences).
% Publication-style figures (no grid, box off, larger text, thicker lines).
% One Monte Carlo sample calibrates BOTH 80% and 95% persistence.
% The same held-out trajectories validate stopping under H0 and H1.
%
% Primary output: manuscript tables with N_80 and N_95 side by side;
% a cell is blank (NaN) unless the WHOLE adaptive stopping procedure
% has an independent H0 one-sided 95% upper false-positive bound < .05.
%
% Persistence means: GIVEN threshold crossed at a checkpoint n,
% threshold is never lost during the NEXT 1000 consecutive paired looks.
% There is NO universal optional-stopping guarantee. In particular,
% checkpoint calibration and persistence AFTER first actual stop differ.
%
% Bayesian reference: Rouder et al. (2009), Psychonomic Bulletin & Review
% 16, 225-237. DOI: 10.3758/PBR.16.2.225 (two-sided JZS BF10;
% Cauchy prior r=sqrt(2)/2 for a paired/one-sample test).
%
% No Stats Toolbox required. Requires MATLAB with discretize and tables.

%% ---------- STUDY SETTINGS (change here) ------------------------------
C.outDir = 'paired_ttest_persistence_80_95_results';
C.targets = [0.80 0.95];
C.effectGrid = 2*(exp(linspace(0,3,26))-1)/(exp(3)-1);
C.nGrid = [4:2:40, 50:10:200, 220:20:1000];
C.followUp = 1000;             % 1000 NEW paired participants, checked at every addition
C.nRep = 200000;               % independent runs per true assumed effect
C.nTraining = 1200000;        % random-effect simulations to calibrate observed |d|
C.nValidateNull = 800000;     % independent true-null runs
C.nValidateH1 = 80000;       % per independent nonzero effect
C.validationEffects = [0 .10 .20 .30 .50 .80 1 1.5 2 3];
C.batchSize = 200;
C.minEligibleAssumed = 200;
C.minEligibleObserved = 100;
C.nullFractionTraining = .25;
C.positiveEffectRange = [.02 2];
C.positiveEffectDistribution = 'uniform';  % or 'loguniform'
C.observedBinEdges = [0:0.1:1, 1.2:0.2:2, 2.25,2.5,3,4,6,Inf];
C.pThresholds = [.05 .01 .001 .0001];
C.bfMatchedN50 = [];   % computed after setting the JZS prior and quadrature
C.bfReference = [3 10 30 100];
C.priorScale = sqrt(2)/2;
C.quadPoints = 160;
% Bayes factors exactly matched to the paired-test p thresholds at N=50 pairs.
% The paired test has df=49 and effective N=50 (not N/2).
q50=betaincinv(C.pThresholds,(50-1)/2,0.5);
t50=sqrt((50-1).*(1./q50-1));
[z50,w50]=halfnormal_nodes(C.quadPoints);
C.bfMatchedN50 = jzs_bf10_t(t50,50,z50,w50,C.priorScale);
C.fprLimit = .05;
C.z = 1.644853626951473;    % ONE-SIDED 95% Wilson bound, for both targets
C.seedAssumed = 20261023;
C.seedTraining = 20261024;
C.seedValidation = 20261025;

% Optional FIGURES mode: regenerate all publication plots from existing results.
% Usage: standalone_paired_ttest_persistence_80_95('figures')
if nargin>0 && strcmpi(mode,'figures')
 resultsFile=fullfile(C.outDir,'FULL_results_80_95.mat');
 assert(exist(resultsFile,'file')==2, ...
  'Cannot regenerate figures: %s does not exist. Run the full study first.',resultsFile);
 R=load(resultsFile,'C','minAssumed','minObserved','safeAssumed','safeObserved');
 C=R.C;binCenter=NaN(C.B,1);
 for b=1:C.B
  if isfinite(C.observedBinEdges(b+1))
   binCenter(b)=mean(C.observedBinEdges(b:b+1));
  end
 end
 for t=1:C.T
  tag=pct_tag(C.targets(t));
  make_loglog_curves(C.effectGrid(:),R.minAssumed(:,:,t), ...
    R.minObserved(:,:,t),binCenter,C,'ALL_',tag, ...
    sprintf('%s persistence: all thresholds',tag));
  make_loglog_curves(C.effectGrid(:),R.safeAssumed(:,:,t), ...
    R.safeObserved(:,:,t),binCenter,C,'SAFE_',tag, ...
    sprintf('%s persistence: FPR-screened thresholds',tag));
 end
 make_comparison_figure(C.effectGrid(:),R.minAssumed,R.minObserved,binCenter,C,'ALL');
 make_comparison_figure(C.effectGrid(:),R.safeAssumed,R.safeObserved,binCenter,C,'SAFE');
 fprintf('Regenerated figures only in %s (no Monte Carlo rerun).\n',C.outDir);
 return
end

assert(isequal(C.targets,[.80 .95]),'This script requires [0.80 0.95] targets.');
assert(issorted(C.nGrid) && numel(unique(C.nGrid))==numel(C.nGrid));
assert(C.nRep>=C.minEligibleAssumed && C.nTraining>=C.minEligibleObserved);
assert(C.followUp>0 && C.nGrid(1)>=3 && C.batchSize>0);
if ~exist(C.outDir,'dir'),mkdir(C.outDir);end

%% ---------- PRECOMPUTE EXACT EVIDENCE BOUNDARIES -----------------------
C.cut = [C.pThresholds C.bfMatchedN50 C.bfReference];
C.S = numel(C.cut); C.T = numel(C.targets);
C.K = numel(C.nGrid); C.A = numel(C.effectGrid);
C.B = numel(C.observedBinEdges)-1;
C.nStart = C.nGrid(1);
C.nEnd = C.nGrid(end)+C.followUp;
C.nFull = C.nStart:C.nEnd;
C.initialIndex = C.nGrid-C.nStart+1;
C.followIndex = C.nGrid+C.followUp-C.nStart+1;

C.names=cell(1,C.S);C.shortNames=cell(1,C.S);
for s=1:C.S
 if s<=numel(C.pThresholds)
  C.names{s}=sprintf('p < %.5g',C.cut(s));tag='p';
 elseif s<=numel(C.pThresholds)+numel(C.bfMatchedN50)
  C.names{s}=sprintf('BF10 >= %.6g (n50 matching)',C.cut(s));tag='BF50';
 else
  C.names{s}=sprintf('BF10 >= %g (reference)',C.cut(s));tag='BFref';
 end
 C.shortNames{s}=mk_label(tag,C.cut(s));
end
C.coreIDs = [1:numel(C.pThresholds), ...
 numel(C.pThresholds)+numel(C.bfMatchedN50)+(1:numel(C.bfReference))];

fprintf('Calculating p and exact JZS critical boundaries ...\n');
df=C.nFull-1;
pCritical=zeros(numel(C.pThresholds),numel(C.nFull));
for j=1:numel(C.pThresholds)
 q=betaincinv(C.pThresholds(j),df/2,0.5);
 pCritical(j,:)=sqrt(df.*(1./q-1));
end
bfCritical=jzs_critical_t(C.nFull,[C.bfMatchedN50 C.bfReference], ...
    C.priorScale,C.quadPoints);
C.critical=[pCritical;bfCritical];
[zq,wq]=halfnormal_nodes(C.quadPoints);
assert(abs(jzs_bf10_t(2.5,50,zq,wq,C.priorScale)-2.5398046346)<5e-5, ...
    'Paired/one-sample JZS numerical benchmark failed.');

%% ---------- STAGE 1: ASSUMED TRUE EFFECT -------------------------------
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
 trueD=C.effectGrid(a);
 for offset=1:C.batchSize:C.nRep
  b=min(C.batchSize,C.nRep-offset+1);
  [absT,~]=simulate_trajectory(b,C.nEnd,C.nFull,trueD*ones(b,1));
  for s=1:C.S
   meets=bsxfun(@ge,absT,C.critical(s,:));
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
 fprintf('Assumed effect %2d/%d, d=%.3f completed (%d replications).\n', ...
 a,C.A,trueD,C.nRep);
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
 writetable(make_wide_table(C.effectGrid(:),minAssumed(:,:,t),'assumed_true_d',C.shortNames), ...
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
 'VariableNames',{'true_d','n_per_group','criterion','threshold', ...
 'eligible_at_N','persisted_all_next_1000','conditional_persistence', ...
 'one_sided_95_Wilson_lower'});
writetable(assumedDetails,fullfile(C.outDir,'ASSUMED_checkpoint_diagnostics.csv'));

%% ---------- STAGE 2: OBSERVED |d| CALIBRATION ---------------------------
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
  trueD=draw_training_effects(b,C.nullFractionTraining, ...
   C.positiveEffectRange,C.positiveEffectDistribution);
  [absT,obsD]=simulate_trajectory(b,C.nEnd,C.nFull,trueD);
  binIndex=discretize(obsD(:,C.initialIndex),C.observedBinEdges);
  assert(all(isfinite(binIndex(:))), 'Observed effect outside bin edges.');
  binLinear=bsxfun(@plus,binIndex,(0:C.K-1)*C.B);
  for s=1:C.S
   meets=bsxfun(@ge,absT,C.critical(s,:));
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
 'observed_abs_d_bin',C.shortNames), ...
 fullfile(C.outDir,['OBSERVED_minimum_N_' targetTag '.csv']));
end

%% ---------- STAGE 3: HELD-OUT STOPPING VALIDATION -----------------------
% Each condition (including null) uses independent trajectories from stages 1-2.
% We validate BOTH targets on exactly the SAME validation trajectories.
rng(C.seedValidation,'twister');
E=numel(C.validationEffects);S=C.S;T=C.T;A=C.A;
countObserved=zeros(E,S,T);countPersistentO=zeros(E,S,T);
meanNSumO=zeros(E,S,T);
countAssumed=zeros(E,S,A,T);countPersistentA=zeros(E,S,A,T);
meanNSumA=zeros(E,S,A,T);
countNaive=zeros(E,S);
nRuns=zeros(E,1);

for e=1:E
 dTrue=C.validationEffects(e);
 if dTrue==0,reps=C.nValidateNull;else,reps=C.nValidateH1;end
 nRuns(e)=reps;
 for offset=1:C.batchSize:reps
  bSize=min(C.batchSize,reps-offset+1);
  [absT,obsD]=simulate_trajectory(bSize,C.nEnd,C.nFull, ...
   dTrue*ones(bSize,1));
  binIndex=discretize(obsD(:,C.initialIndex),C.observedBinEdges);
  rr=repmat(1:C.K,bSize,1);
  gridLinear=sub2ind([C.K,C.B],rr,binIndex);
  for s=1:S
   passesFull=bsxfun(@ge,absT,C.critical(s,:));
   crosses=passesFull(:,C.initialIndex);
   countNaive(e,s)=countNaive(e,s)+sum(any(crosses,2));
   failureCum=cumsum(~passesFull,2);
   for t=1:T
    % Rule 1: observed Cohen d bin is determined at each checkpoint.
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
 fprintf('Validation actual d=%.2f, %d trajectories (80%% and 95%%).\n',dTrue,reps);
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
 'VariableNames',{'persistence_target','actual_true_d','criterion', ...
 'threshold','n_experiments','probability_stops_for_effect', ...
 'naive_first_crossing_rate','mean_N_censored_at_max', ...
 'actual_persistence_given_first_stop','overall_H0_FPR','H0_one_sided95_upper_FPR'});
writetable(obsValidation,fullfile(C.outDir,'VALIDATION_observed_all.csv'));
writetable(obsValidation(obsValidation.actual_true_d==0,:), ...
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
 'VariableNames',{'persistence_target','assumed_true_d','actual_true_d', ...
 'criterion','threshold','probability_stops_for_effect', ...
 'mean_N_censored_at_max','actual_persistence_given_first_stop', ...
 'overall_H0_FPR','H0_one_sided95_upper_FPR'});
writetable(assumedValidation,fullfile(C.outDir,'VALIDATION_assumed_all.csv'));
writetable(assumedValidation(assumedValidation.actual_true_d==0,:), ...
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
 'assumed_true_d',C.shortNames), ...
 fullfile(C.outDir,['PAPER_assumed_safe_' targetTag '_WIDE.csv']));
 writetable(make_wide_table(binLabels,safeObserved(:,:,t), ...
 'observed_abs_d_bin',C.shortNames), ...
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
 'VariableNames',{'assumed_true_d','criterion','threshold', ...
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
 'VariableNames',{'observed_abs_d_bin','criterion','threshold', ...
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
 'upperAssumed','upperObserved','safeAssumed','safeObserved');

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
 C.pThresholds,C.bfMatchedN50,C.bfReference,C.priorScale,C.quadPoints};
end
function s=training_settings(C)
s={C.nGrid,C.followUp,C.nTraining,C.seedTraining,C.observedBinEdges, ...
 C.pThresholds,C.bfMatchedN50,C.bfReference,C.priorScale,C.quadPoints, ...
 C.nullFractionTraining,C.positiveEffectRange,C.positiveEffectDistribution};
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
function [absT,obsD]=simulate_trajectory(B,nEnd,nValues,trueD)
% Paired design: simulate within-participant difference scores directly.
D=bsxfun(@plus,randn(B,nEnd),trueD(:));
S=cumsum(D,2);
Q=cumsum(D.^2,2);
clear D
x=S(:,nValues);
v=nValues-1;
sumsq=Q(:,nValues);
varD=bsxfun(@rdivide,sumsq-bsxfun(@rdivide,x.^2,nValues),v);
varD=max(varD,realmin('double'));
obsD=abs(bsxfun(@rdivide,x,nValues))./sqrt(varD);
absT=bsxfun(@times,obsD,sqrt(nValues));
end
function trueD=draw_training_effects(n,pNull,range,dist)
trueD=zeros(n,1);sel=rand(n,1)>=pNull;k=sum(sel);
if strcmpi(dist,'uniform')
 trueD(sel)=range(1)+(range(2)-range(1))*rand(k,1);
elseif strcmpi(dist,'loguniform')
 trueD(sel)=exp(log(range(1))+(log(range(2))-log(range(1)))*rand(k,1));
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
function crit=jzs_critical_t(nValues,bfThresholds,r,Q)
[z,w]=halfnormal_nodes(Q);
crit=zeros(numel(bfThresholds),numel(nValues));
for s=1:numel(bfThresholds)
 target=bfThresholds(s);
 lo=zeros(size(nValues));hi=5*ones(size(nValues));
 vals=jzs_bf10_t(hi,nValues,z,w,r);iterations=0;
 while any(vals<target)
  id=vals<target;hi(id)=2*hi(id);
  vals=jzs_bf10_t(hi,nValues,z,w,r);
  iterations=iterations+1;
  assert(iterations<30,'Unable to bracket JZS threshold');
 end
 for it=1:45
  mid=(lo+hi)/2;v=jzs_bf10_t(mid,nValues,z,w,r);
  below=v<target;lo(below)=mid(below);hi(~below)=mid(~below);
 end
 crit(s,:)=(lo+hi)/2;
end
end
function BF10=jzs_bf10_t(t,nSubjects,z,w,r)
% JZS Bayes factor for paired / one-sample t-test.
t=t(:)';nSubjects=nSubjects(:)';
if isscalar(nSubjects),nSubjects=nSubjects+zeros(size(t));end
if isscalar(t),t=t+zeros(size(nSubjects));end
v=nSubjects-1;q=t.^2./v;
h=bsxfun(@rdivide,z.^2,bsxfun(@plus,z.^2,nSubjects.*r.^2));
logRatio=bsxfun(@times,(v+1)/2, ...
 bsxfun(@minus,log1p(q),log1p(bsxfun(@times,h,q))));
BF10=sum(bsxfun(@times,w.*sqrt(h),exp(logRatio)),1);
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
fig=figure('Color','w','Position',[80 80 1490 930]);
for panel=1:4
 ax=subplot(2,2,panel);hold(ax,'on');
 if panel<=2,xx=assX;mat=assN;else,xx=obsX;mat=obsN;end
 if mod(panel,2)==1
  ids=C.coreIDs(C.coreIDs<=numel(C.pThresholds));family='p thresholds';
 else
  ids=C.coreIDs(C.coreIDs>numel(C.pThresholds));family='BF thresholds';
 end
 for z=1:numel(ids)
  s=ids(z);yy=mat(:,s);valid=isfinite(xx)&xx>0&isfinite(yy)&yy>0;
  if any(valid)
   yplot=yy;yplot(~valid)=NaN;
   plot(ax,xx,yplot,'o-','LineWidth',2.8,'MarkerSize',7, ...
    'MarkerFaceColor','w','DisplayName',C.names{s});
  end
 end
 set_log_numeric_ticks(max(C.nGrid),ax);
 apply_pub_axes(ax);
 if panel<=2,type='Assumed true d_z';else,type='Observed |d_z| bin';end
 title(ax,[type ' â ' family],'FontSize',18,'FontWeight','bold');
 xlabel(ax,'Effect size (Cohen''s d_z)','FontSize',16,'FontWeight','bold');
 ylabel(ax,'Minimum participant pairs','FontSize',16,'FontWeight','bold');
 legend(ax,'Location','best','FontSize',10,'Box','off');
end
try,sgtitle(sprintf('%s; %d future additions',ttl,C.followUp), ...
 'FontSize',20,'FontWeight','bold');catch,end
out=fullfile(C.outDir,['FIGURE_' prefix tag '.png']);
print(fig,out,'-dpng','-r220');
try,savefig(fig,strrep(out,'.png','.fig'));catch,end
close(fig);
end
function make_comparison_figure(assX,assN,obsN,obsX,C,suffix)
fig=figure('Color','w','Position',[100 90 1250 550]);
pid=find(abs(C.cut-.001)<1e-12,1,'first');
bid=find(C.cut==10,1,'last');
assert(~isempty(pid)&&~isempty(bid));
for p=1:2
 ax=subplot(1,2,p);hold(ax,'on');
 if p==1,xx=assX;N=assN;stype='Assumed true d_z';
 else,xx=obsX;N=obsN;stype='Observed |d_z| bin';end
 for t=1:C.T
  for j=1:2
   if j==1,s=pid;label='p < 0.001';else,s=bid;label='BF10 >= 10';end
   yy=N(:,s,t);valid=isfinite(xx)&xx>0&isfinite(yy)&yy>0;
   yy(~valid)=NaN;
   if t==1,ls='--';else,ls='-';end
   plot(ax,xx,yy,'LineStyle',ls,'LineWidth',3.2,'Marker','o','MarkerSize',7, ...
    'MarkerFaceColor','w','DisplayName',sprintf('%s, %s',label,pct_tag(C.targets(t))));
  end
 end
 set_log_numeric_ticks(max(C.nGrid),ax);
 apply_pub_axes(ax);
 title(ax,stype,'FontSize',18,'FontWeight','bold');
 xlabel(ax,'Effect size (Cohen''s d_z)','FontSize',16,'FontWeight','bold');
 ylabel(ax,'Minimum participant pairs','FontSize',16,'FontWeight','bold');
 legend(ax,'Location','best','FontSize',11,'Box','off');
end
try,sgtitle(['80% versus 95% persistence; ' suffix ' thresholds'], ...
 'FontSize',20,'FontWeight','bold');catch,end
print(fig,fullfile(C.outDir,['FIGURE_compare_P80_P95_' suffix '.png']),'-dpng','-r220');
close(fig);
end
function set_log_numeric_ticks(maxN,ax)
if nargin<2,ax=gca;end
set(ax,'XScale','log','YScale','log');
set(ax,'XTick',[.02 .05 .1 .2 .3 .5 1 2 3 4 6]);
set(ax,'XTickLabel',{'0.02','0.05','0.1','0.2','0.3','0.5','1','2','3','4','6'});
set(ax,'YTick',[4 6 10 20 50 100 200 500 1000]);
set(ax,'YTickLabel',{'4','6','10','20','50','100','200','500','1000'});
xlim(ax,[.02 6]);ylim(ax,[4 maxN]);
end
function apply_pub_axes(ax)
set(ax,'FontSize',14,'LineWidth',1.8,'Box','off','TickDir','out', ...
 'TickLength',[0.018 0.018],'XMinorTick','off','YMinorTick','off');
grid(ax,'off');
end

