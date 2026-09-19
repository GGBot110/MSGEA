classdef MSGEA < ALGORITHM
% <multi> <real/integer/binary> <large/none> <sparse>

% Scoring (PCVS), Elite-Directed Value Descent (EDVD), quality-weighted
% statistical guidance, and adaptive dimensional cascade.
% nPairs --- 30 --- Max variable pairs tested per PCVS round


%------------------------------- Copyright --------------------------------
% Copyright (c) 2026 BIMK Group. You are free to use the PlatEMO for
% research purposes. All publications which use this platform or any code
% in the platform should acknowledge the use of "PlatEMO" and reference "Ye
% Tian, Ran Cheng, Xingyi Zhang, and Yaochu Jin, PlatEMO: A MATLAB platform
% for evolutionary multi-objective optimization [educational forum], IEEE
% Computational Intelligence Magazine, 2017, 12(4): 73-87".
%--------------------------------------------------------------------------

    methods
        function main(Algorithm,Problem)
            [nPairs] = Algorithm.ParameterSet(30);
            isBinary = all(Problem.encoding == 4);
            D        = Problem.D;

            %% ===== Phase 1: Initial scan =====
            [pv,InitDec,InitMask,InitPop] = PriorScan(Problem,isBinary);

            %% ===== Phase 2: Best-probe initialization =====
            % Estimate best value per dimension from prior scan results
            lo = Problem.lower; up = Problem.upper;
            if isscalar(lo), lo = repmat(lo,1,D); end
            if isscalar(up), up = repmat(up,1,D); end
            initVal = zeros(1,D);
            for j = 1 : D
                activeInScan = InitMask(:,j);
                if any(activeInScan)
                    ranks = NDSort([InitPop(activeInScan).objs,InitPop(activeInScan).cons],inf);
                    [~,best] = min(ranks);
                    vals = InitDec(activeInScan,j);
                    initVal(j) = vals(best);
                else
                    initVal(j) = (lo(j)+up(j))/2;
                end
            end
            span = up - lo;
            span(Problem.encoding==4) = 1;
            Dec  = repmat(initVal,Problem.N,1) + randn(Problem.N,D).*repmat(0.12*span,Problem.N,1);
            Dec(:,Problem.encoding==4) = 1;
            Dec  = min(max(Dec,repmat(Problem.lower,Problem.N,1)),repmat(Problem.upper,Problem.N,1));
            Mask = false(Problem.N,D);
            for i = 1 : Problem.N
                Mask(i,TournamentSelection(2,ceil(0.5*rand*D),pv)) = 1;
            end
            Population = Evaluate(Problem,Dec,Mask,isBinary);
            [Population,Dec,Mask,FrontNo,CrowdDis] = SPEA2Select(...
                [Population,InitPop],[Dec;InitDec],[Mask;InitMask],Problem.N);

            %% ===== Phase 2.5: Variable grouping =====
            % Group variables by importance (pv-based partitioning) so that
            % correlated/related variables can be coherently activated together.
            % This addresses variable interaction in real-world sparse problems.
            nGroups = min(max(ceil(D/50), 3), 15);
            [~,pvOrder] = sort(pv);  % ascending: low pv = important
            groupLabel = zeros(1, D);
            groupSize  = ceil(D / nGroups);
            for g = 1 : nGroups
                startIdx = (g-1)*groupSize + 1;
                endIdx   = min(g*groupSize, D);
                groupLabel(pvOrder(startIdx:endIdx)) = g;
            end

            %% ===== Phase 3: Initialize tracking =====
            sv             = zeros(1,D);
            lastEliteCount = 0;
            lockStatus     = zeros(1,D);  % 0=free, -1=locked zero, 1=locked active
            lockStamp      = zeros(1,D);  % FE at which lock decision was made
            groupSv        = zeros(1, nGroups);  % sv averaged per group
            groupProb      = 0.25;              % probability of group-level flip
            % Adaptive frequencies: scale with D to balance exploration vs speed
            dFrac          = min(1, (D-100)/900);  % 0@D=100, 1@D>=1000
            pcvsFreq       = 0.065 - 0.025*dFrac;  % 6.5% → 4%
            edvdFreq       = 0.14 - 0.06*dFrac;    % 14% → 8%
            edvdFrac       = 0.35 + 0.25*dFrac;    % 0.35 → 0.60 (fraction of active vars)
            pcvsNextFE     = Problem.FE + Problem.maxFE * pcvsFreq;
            edvdNextFE     = Problem.FE + Problem.maxFE * edvdFreq;
            lockCheckFE    = Problem.FE + Problem.maxFE * 0.10;
            % Cluster separation: large = easy problem, small = hard
            pvSorted = sort(pv);
            nEdge = ceil(D*0.2);
            sepScore = (mean(pvSorted(end-nEdge+1:end)) - mean(pvSorted(1:nEdge))) / max(std(pv),1e-12);
            % Problem-adaptive factor: 1=easy(SMOP), 0=hard(real-world)
            adapt = max(0, min(1, sepScore/5));
            pcvsFreq  = pcvsFreq * (0.5 + 0.5*adapt);   % 50%→100% of base freq
            edvdFreq  = edvdFreq * (0.5 + 0.5*adapt);
            edvdFrac  = edvdFrac * (0.5 + 0.5*adapt);

            USE_PCVS = true;  USE_EDVD = true;  % set to false to disable

            %% ===== Phase 4: Main loop =====
            while Algorithm.NotTerminated(Population)
                delta = Problem.FE / Problem.maxFE;
                MatingPool = TournamentSelection(2,2*Problem.N,FrontNo,-CrowdDis);
                FirstMask  = Mask(FrontNo==1,:);
                FirstDec   = Population(FrontNo==1).decs;
                FirstFit   = CalFitness(Population(FrontNo==1));

                % ---- Update fv (filter vector) ----
                fv = std(FirstDec,0,1);
                fv(:,Problem.encoding==4) = sum(FirstMask(:,Problem.encoding==4),1);

                % ---- Update quality-weighted sv ----
                w = 1 ./ max(FirstFit, 0.01);
                w = w / sum(w);
                svNew = w * FirstMask;
                tempNum = size(FirstMask,1);
                sv = (lastEliteCount/(lastEliteCount+tempNum))*sv + ...
                     (tempNum/(lastEliteCount+tempNum))*svNew;
                lastEliteCount = tempNum;

                % ---- Dynamic pv update (all problem types) ----
                % Incorporate sv into pv so that variable importance evolves
                % during search, rather than relying solely on initial scan.
                % This is critical for real-world problems where variable
                % importance shifts as the search progresses.
                % Condition delta < 0.618 prevents late-stage pv runaway;
                % normalization keeps pv in a bounded range.
                % Now enabled for binary problems too — essential for PM/CN/FS
                % where pv continues to guide mask variation.
                if delta < 0.618
                    pv = pv .* (1 - sv) * sqrt(delta) + pv;
                    pv = pv / (median(pv) + 1e-12);  % normalize so median=1
                end

                % ---- Update group sv (mean sv per group, only free vars) ----
                freeMaskForGroup = lockStatus == 0;
                for g = 1 : nGroups
                    gMembers = find(groupLabel == g & freeMaskForGroup);
                    if ~isempty(gMembers)
                        groupSv(g) = mean(sv(gMembers));
                    end
                end

                % ---- Dual-operator mask evolution ----
                ParentDec  = Dec(MatingPool,:);
                ParentMask = Mask(MatingPool,:);
                gProb = groupProb * (1 - delta*0.5);  % decreases over time
                if rand < 1/(1+exp(20*(delta-0.5)))
                    [~,OffMask] = Operator_PvFv(Problem,ParentDec,ParentMask,pv,fv,delta,groupLabel,nGroups,groupSv,gProb,lockStatus);
                else
                    [~,OffMask] = Operator_Sv(Problem,ParentDec,ParentMask,sv,delta,adapt,groupLabel,nGroups,groupSv,gProb,lockStatus);
                end

                % ---- Real-valued variation (active only) ----
                if ~isBinary
                    OffDec = RealVariation(Problem,ParentDec,OffMask,lockStatus);
                else
                    OffDec = double(OffMask);
                end

                Offspring = Evaluate(Problem,OffDec,OffMask,isBinary);
                [Population,Dec,Mask,FrontNo,CrowdDis] = SPEA2Select(...
                    [Population,Offspring],[Dec;OffDec],[Mask;OffMask],Problem.N);

                % ---- Periodic: Pairwise Contrastive Scoring ----
                if USE_PCVS && ~isBinary && Problem.FE >= pcvsNextFE
                    pcvsNextFE = Problem.FE + Problem.maxFE * pcvsFreq;
                    [pv,lockStatus,lockStamp] = PairwiseScoring(...
                        Problem,Population,Dec,Mask,pv,isBinary,nPairs,lockStatus,lockStamp);
                end

                % ---- Periodic: Elite-Directed Value Descent ----
                if USE_EDVD && ~isBinary && delta > 0.25 && Problem.FE >= edvdNextFE
                    edvdNextFE = Problem.FE + Problem.maxFE * edvdFreq;
                    [Population,Dec] = ValueDescent(Problem,Population,Dec,Mask,lockStatus,edvdFrac);
                    % EDVD changes objectives; refresh metadata without reselecting.
                    FrontNo = NDSort(Population.objs,inf);
                    CrowdDis = CrowdingDistance(Population.objs,FrontNo);
                end

                % ---- Periodic: conservative dimensional cascade ----
                if Problem.FE >= lockCheckFE
                    lockCheckFE = Problem.FE + Problem.maxFE * 0.10;
                    [lockStatus,lockStamp] = CascadeCheck(...
                        lockStatus,lockStamp,Mask,Dec,FrontNo,Problem,delta,sepScore);
                end

            end
        end
    end
end

%% ====================== PRIOR SCAN ======================
function [pv,DecOut,MaskOut,PopOut] = PriorScan(Problem,isBinary)
    D        = Problem.D;
    Interval = (Problem.upper - Problem.lower) ./ 5;
    PopOut   = []; DecOut = []; MaskOut = [];
    pv       = zeros(1,D);
    nPass    = 1 + 4*any(Problem.encoding~=4);

    for i = 1 : nPass
        for j = 1 : 2
            Dec = unifrnd(repmat(Problem.lower+Interval*(i-1),D,1),...
                         repmat(Problem.lower+Interval*i,D,1));
            Dec(:,Problem.encoding==4) = 1;
            Mask = eye(D);
            Pop  = Evaluate(Problem,Dec,Mask,isBinary);
            pv   = pv + NDSort([Pop.objs,Pop.cons],inf);
            [PopOut,DecOut,MaskOut,~,~] = SPEA2Select(...
                [PopOut,Pop],[DecOut;Dec],[MaskOut;Mask],500);
        end
    end
    pv = pv / (nPass*2);
end

%% ====================== OPERATOR: PvFv ======================
function [OffDec,OffMask] = Operator_PvFv(Problem,ParentDec,ParentMask,pv,fv,delta,groupLabel,nGroups,groupSv,gProb,lockStatus)
    [N,D] = size(ParentDec);
    P1Mask = ParentMask(1:N/2,:);
    P2Mask = ParentMask(N/2+1:end,:);
    OffMask = P1Mask;

    % Group-level coherent flip: activate/deactivate correlated variable
    % subsets together, addressing variable interaction in real-world problems.
    % This operates BEFORE per-bit crossover so that group structure provides
    % a coherent "starting point" that per-bit operations can then fine-tune.
    halfN = N/2;
    freeMask = lockStatus == 0;  % only flip free (unlocked) variables
    globalPvMedian = median(pv(freeMask));
    for i = 1 : halfN
        if rand < gProb
            gIdx = randi(nGroups);
            gMembers = find(groupLabel == gIdx & freeMask);
            if isempty(gMembers), continue; end

            gPv = mean(pv(gMembers));
            if gPv < globalPvMedian  % important group → encourage activation
                inactive = gMembers(~OffMask(i, gMembers));
                if ~isempty(inactive)
                    % Activate a coherent subset (30-60% of inactive members)
                    frac = 0.3 + 0.3*rand;
                    nAct = min(numel(inactive), max(1, ceil(numel(inactive)*frac)));
                    actIdx = inactive(randperm(numel(inactive), nAct));
                    OffMask(i, actIdx) = 1;
                end
            else  % unimportant group → encourage deactivation
                active = gMembers(OffMask(i, gMembers));
                if ~isempty(active)
                    frac = 0.3 + 0.3*rand;
                    nDeact = min(numel(active), max(1, ceil(numel(active)*frac)));
                    deactIdx = active(randperm(numel(active), nDeact));
                    OffMask(i, deactIdx) = 0;
                end
            end
        end
    end

    % Single-bit crossover guided by pv
    for i = 1 : N/2
        if rand < 0.5
            idx = find(P1Mask(i,:) & ~P2Mask(i,:));
            if ~isempty(idx)
                OffMask(i,idx(TournamentSelection(2,1,-pv(idx)))) = 0;
            end
        else
            idx = find(~P1Mask(i,:) & P2Mask(i,:));
            if ~isempty(idx)
                OffMask(i,idx(TournamentSelection(2,1,pv(idx)))) = 1;
            end
        end
    end

    % Single-bit mutation guided by pv or fv
    fVec = double(fv > 0);
    for i = 1 : N/2
        if rand < delta
            idx = find(OffMask(i,:) ~= fVec);
            if ~isempty(idx)
                if rand < 0.5
                    OffMask(i,idx(TournamentSelection(2,1,-fv(idx)))) = 1;
                else
                    OffMask(i,idx(TournamentSelection(2,1,fv(idx)))) = 0;
                end
            end
        else
            if rand < 0.5
                idx = find(OffMask(i,:) & pv > median(pv));
                if ~isempty(idx)
                    OffMask(i,idx(TournamentSelection(2,1,-pv(idx)))) = 0;
                end
            else
                idx = find(~OffMask(i,:) & pv < median(pv));
                if ~isempty(idx)
                    OffMask(i,idx(TournamentSelection(2,1,pv(idx)))) = 1;
                end
            end
        end
    end

    % Safety
    for i = 1 : N/2
        if ~any(OffMask(i,:))
            [~,best] = min(pv);
            OffMask(i,best) = 1;
        end
    end
    OffDec = [];
end

%% ====================== OPERATOR: Sv (quality-weighted) ======================
function [OffDec,OffMask] = Operator_Sv(Problem,ParentDec,ParentMask,sv,delta,adapt,groupLabel,nGroups,groupSv,gProb,lockStatus)
    [N,D] = size(ParentDec);
    P1Mask = ParentMask(1:N/2,:);
    P2Mask = ParentMask(N/2+1:end,:);
    OffMask = P1Mask;

    % Group-level coherent flip: activate/deactivate variable groups based
    % on group sv, addressing variable interaction in real-world problems.
    % High groupSv → group tends to be important → encourage activation.
    % Low groupSv  → group tends to be unimportant → encourage deactivation.
    halfN = N/2;
    freeMask = lockStatus == 0;
    for i = 1 : halfN
        if rand < gProb
            gIdx = randi(nGroups);
            gMembers = find(groupLabel == gIdx & freeMask);
            if isempty(gMembers), continue; end

            gSvVal = groupSv(gIdx);
            if gSvVal > 0.4  % important group → activate coherent subset
                inactive = gMembers(~OffMask(i, gMembers));
                if ~isempty(inactive)
                    frac = max(0.2, gSvVal);
                    nAct = min(numel(inactive), max(1, ceil(numel(inactive)*frac)));
                    actIdx = inactive(randperm(numel(inactive), nAct));
                    OffMask(i, actIdx) = 1;
                end
            elseif gSvVal < 0.15  % unimportant group → deactivate coherent subset
                active = gMembers(OffMask(i, gMembers));
                if ~isempty(active)
                    frac = max(0.2, 1 - gSvVal);
                    nDeact = min(numel(active), max(1, ceil(numel(active)*frac)));
                    deactIdx = active(randperm(numel(active), nDeact));
                    OffMask(i, deactIdx) = 0;
                end
            end
        end
    end

    rateTurnOff = 1 - sv;
    rateTurnOn  = sv;
    mutScale  = 2.0 - adapt;  % 2x on hard problems, 1x on easy
    baseMutRate = mutScale / D;

    for i = 1 : N/2
        % --- Sv-guided crossover: rate-based exchange ---
        diff = find(P1Mask(i,:) ~= P2Mask(i,:));
        if ~isempty(diff)
            onPos  = find(OffMask(i,diff));
            offPos = find(~OffMask(i,diff));
            r = zeros(1,length(diff));
            r(onPos)  = rateTurnOff(diff(onPos));
            r(offPos) = rateTurnOn(diff(offPos));
            exchange = rand(1,length(diff)) < r;
            if any(exchange)
                OffMask(i,diff(exchange)) = ~OffMask(i,diff(exchange));
            end
        end

        % --- Sv-guided mutation with decay ---
        mutRate = baseMutRate * (1 - 0.9*max(0,delta-0.4)/0.6);
        idx = find(rand(1,D) < mutRate);
        if ~isempty(idx)
            onPos  = find(OffMask(i,idx));
            offPos = find(~OffMask(i,idx));
            r = zeros(1,length(idx));
            r(onPos)  = rateTurnOff(idx(onPos));
            r(offPos) = rateTurnOn(idx(offPos));
            exchange = rand(1,length(idx)) < r;
            if any(exchange)
                OffMask(i,idx(exchange)) = ~OffMask(i,idx(exchange));
            end
        end
    end

    for i = 1 : N/2
        if ~any(OffMask(i,:))
            [~,best] = max(sv);
            OffMask(i,best) = 1;
        end
    end
    OffDec = [];
end

%% ====================== REAL-VALUED VARIATION ======================
function OffDec = RealVariation(Problem,ParentDec,OffMask,lockStatus)
    P1 = ParentDec(1:floor(end/2),:);
    P2 = ParentDec(floor(end/2)+1:floor(end/2)*2,:);
    [N,D] = size(P1);
    delta = Problem.FE / Problem.maxFE;

    % Slower disC growth at high D to maintain exploration longer
    dSlow  = 1 - 0.20*min(1,(D-100)/900);  % 1@D=100, 0.80@D>=1000
    disC   = 20 + 80*delta^2 * dSlow;
    disM   = disC;

    % SBX crossover
    beta = zeros(N,D);
    mu   = rand(N,D);
    beta(mu<=0.5) = (2*mu(mu<=0.5)).^(1/(disC+1));
    beta(mu>0.5)  = (2-2*mu(mu>0.5)).^(-1/(disC+1));
    beta = beta .* (-1).^randi([0,1],N,D);
    beta(rand(N,D)<0.5) = 1;
    OffDec = (P1+P2)/2 + beta.*(P1-P2)/2;
    Lower = repmat(Problem.lower,N,1);
    Upper = repmat(Problem.upper,N,1);
    OffDec = min(max(OffDec,Lower),Upper);

    % Locked zero dims → value 0
    for i = 1 : N
        OffDec(i,lockStatus==-1) = 0;
    end

    % PM only on free active variables
    freeSite = OffMask & repmat(lockStatus==0,N,1);
    nActive  = sum(freeSite,2);
    nActive(nActive<1) = 1;
    mutDecay = 1 - 0.90*max(0,delta-0.6)/0.4;
    Site = freeSite & rand(N,D) < mutDecay./repmat(nActive,1,D);

    mu = rand(N,D);
    temp = Site & mu<=0.5;
    OffDec(temp) = OffDec(temp) + (Upper(temp)-Lower(temp)).* ...
        ((2.*mu(temp)+(1-2.*mu(temp)).*(1-(OffDec(temp)-Lower(temp))./(Upper(temp)-Lower(temp))).^(disM+1)).^(1/(disM+1))-1);
    temp = Site & mu>0.5;
    OffDec(temp) = OffDec(temp) + (Upper(temp)-Lower(temp)).* ...
        (1-(2.*(1-mu(temp))+2.*(mu(temp)-0.5).*(1-(Upper(temp)-OffDec(temp))./(Upper(temp)-Lower(temp))).^(disM+1)).^(1/(disM+1)));

    % Locked zero → enforce value 0
    for i = 1 : N
        OffDec(i,lockStatus==-1) = 0;
    end

    OffDec = min(max(OffDec,Lower),Upper);
end

%% ====================== PAIRWISE CONTRASTIVE SCORING ======================
function [pv,lockStatus,lockStamp] = PairwiseScoring(Problem,Population,Dec,Mask,pv,isBinary,nPairs,lockStatus,lockStamp)
    nPairs = max(nPairs, ceil(Problem.D/10));  % scale with D for high-D coverage
    if Problem.FE + nPairs >= Problem.maxFE, return; end
    free = find(lockStatus == 0);
    if numel(free) < 4, return; end

    % Strategic pair selection: pair low-pv (critical-like) with high-pv (zero-like)
    % to directly test classification boundaries
    pvFree = pv(free);
    pvSorted = sort(pvFree);
    nLow  = max(2, ceil(numel(free)*0.20));
    nHigh = max(2, ceil(numel(free)*0.20));
    threshLow  = pvSorted(nLow);
    threshHigh = pvSorted(end-nHigh+1);
    lowGroup  = free(pvFree <= threshLow);
    highGroup = free(pvFree >= threshHigh);
    midGroup  = free(pvFree > threshLow & pvFree < threshHigh);

    nTest = min(nPairs, min(numel(lowGroup), numel(highGroup)));
    nTest = max(nTest, min(nPairs, floor(numel(midGroup)/2)));
    nTest = min(nTest, nPairs);
    if nTest < 2, nTest = min(nPairs, floor(numel(free)/2)); end
    if nTest < 2, return; end

    % Build pairs: low-high boundary pairs + mid-mid uncertain pairs
    pairList = zeros(nTest,2);
    nLH = min(floor(nTest*0.6), min(numel(lowGroup), numel(highGroup)));
    for k = 1 : nLH
        pairList(k,:) = [lowGroup(randi(numel(lowGroup))), highGroup(randi(numel(highGroup)))];
    end
    for k = nLH+1 : nTest
        if numel(midGroup) >= 2
            pairList(k,:) = midGroup(randperm(numel(midGroup),2));
        else
            pairList(k,:) = free(randperm(numel(free),2));
        end
    end

    testDec  = zeros(nTest,Problem.D);
    testMask = false(nTest,Problem.D);
    FrontNo  = NDSort([Population.objs,Population.cons],1);
    eliteM   = Mask(FrontNo==1,:);
    eliteD   = Dec(FrontNo==1,:);

    for k = 1 : nTest
        a = pairList(k,1); b = pairList(k,2);
        testMask(k,[a,b]) = true;
        if isBinary
            testDec(k,[a,b]) = 1;
        else
            for dim = [a,b]
                vals = eliteD(eliteM(:,dim),dim);
                if isempty(vals)
                    testDec(k,dim) = (Problem.lower(dim)+Problem.upper(dim))/2;
                else
                    testDec(k,dim) = median(vals);
                end
            end
        end
    end

    testPop = Evaluate(Problem,testDec,testMask,isBinary);
    allObj  = [Population.objs; testPop.objs];
    allCons = [Population.cons; testPop.cons];
    rankAll = NDSort([allObj,allCons],inf);

    for k = 1 : nTest
        a = pairList(k,1); b = pairList(k,2);
        r = rankAll(end - nTest + k);
        if r == 1
            pv(a) = pv(a)*0.82; pv(b) = pv(b)*0.82;
        elseif r <= 3
            pv(a) = pv(a)*0.94; pv(b) = pv(b)*0.94;
        elseif r <= 5
            % neutral — no change
        else
            pv(a) = pv(a)*1.08; pv(b) = pv(b)*1.08;
        end
        % Auto-lock: if pair consistently performs poorly, suggest zero-lock
        if r >= 20 && pv(a) > 2*median(pv) && pv(b) > 2*median(pv)
            lockStatus([a,b]) = -1;
            lockStamp([a,b])  = Problem.FE;
        end
    end
end

%% ====================== ELITE-DIRECTED VALUE DESCENT ======================
function [Population,Dec] = ValueDescent(Problem,Population,Dec,Mask,lockStatus,edvdFrac)
    FrontNo  = NDSort([Population.objs,Population.cons],1);
    eliteIdx = find(FrontNo == 1);
    if isempty(eliteIdx), return; end

    CrowdDist  = CrowdingDistance(Population.objs,FrontNo);
    eliteCrowd = CrowdDist(eliteIdx);
    [~,divOrd] = sort(eliteCrowd,'descend');
    eliteIdx   = eliteIdx(divOrd(1:min(3,numel(eliteIdx))));

    D       = Problem.D;
    lower   = Problem.lower;
    upper   = Problem.upper;
    delta   = Problem.FE / Problem.maxFE;
    isBin   = Problem.encoding == 4;

    % Scale sigma with problem dimensionality (stronger at high D)
    sigma = 0.08 * max(0.005, 1-0.80*max(0,delta-0.2)/0.8);
    sigma = sigma * (1 + 0.6*log10(D/100));  % 1.0x(D=100) to ~1.6x(D=1000)

    for e = 1 : numel(eliteIdx)
        idx    = eliteIdx(e);
        eliteD = Dec(idx,:);
        eliteM = Mask(idx,:);
        active = find(eliteM & lockStatus~=-1);
        if isempty(active), continue; end

        % Uniform order avoids favoring coordinates solely by their indices.
        % Retain the original test count, steps and acceptance rules.
        activeDesc = active(randperm(numel(active)));
        nTest = min(numel(activeDesc), max(5, ceil(numel(activeDesc)*edvdFrac)));
        testOrder = activeDesc(1:nTest);
        nImproved = 0;

        for j = testOrder
            if isBin(j), continue; end
            span  = max(upper(j)-lower(j), 1e-6);
            step  = sigma * span;

            testDec = eliteD;
            testDec(j) = min(upper(j), eliteD(j) + step);
            testSol = Evaluate(Problem,testDec,eliteM,false);
            if Dominates(testSol,Population(idx))
                Population(idx) = testSol; Dec(idx,:) = testDec;
                eliteD = testDec; nImproved = nImproved + 1;
                if nImproved >= 3, break; end
                continue;
            end

            testDec(j) = max(lower(j), eliteD(j) - step);
            testSol = Evaluate(Problem,testDec,eliteM,false);
            if Dominates(testSol,Population(idx))
                Population(idx) = testSol; Dec(idx,:) = testDec;
                eliteD = testDec; nImproved = nImproved + 1;
                if nImproved >= 3, break; end
            end
        end

        % Second pass: DE-style toward elite consensus for active variables
        if delta > 0.4
            eliteMAll = Mask(FrontNo==1,:);
            eliteDAll = Dec(FrontNo==1,:);
            for j = testOrder
                if isBin(j), continue; end
                eVals = eliteDAll(eliteMAll(:,j), j);
                if numel(eVals) < 3, continue; end
                target = median(eVals);
                step = 0.3 * (1 - 0.7*max(0,delta-0.5)/0.5) * abs(target - eliteD(j));
                if step < 1e-6, continue; end
                dir = sign(target - eliteD(j));
                testDec = eliteD;
                testDec(j) = min(max(eliteD(j) + dir*step, lower(j)), upper(j));
                if testDec(j) == eliteD(j), continue; end
                testSol = Evaluate(Problem,testDec,eliteM,false);
                if ~Dominates(Population(idx),testSol)
                    Population(idx) = testSol; Dec(idx,:) = testDec;
                    eliteD = testDec; nImproved = nImproved + 1;
                    if nImproved >= 3, break; end
                end
            end
        end

        % Third pass: pair perturbation for coupled-variable problems
        if delta > 0.30 && numel(testOrder) >= 2
            pairSigma = sigma * 0.7;
            for p = 1 : min(15, floor(numel(testOrder)/2))
                j1 = testOrder(2*p-1); j2 = testOrder(2*p);
                if isBin(j1) || isBin(j2), continue; end
                span1 = max(upper(j1)-lower(j1), 1e-6);
                span2 = max(upper(j2)-lower(j2), 1e-6);
                step1 = pairSigma * span1;
                step2 = pairSigma * span2;

                testDec = eliteD;
                testDec(j1) = min(upper(j1), eliteD(j1) + step1);
                testDec(j2) = max(lower(j2), eliteD(j2) - step2);
                testSol = Evaluate(Problem,testDec,eliteM,false);
                if Dominates(testSol,Population(idx))
                    Population(idx) = testSol; Dec(idx,:) = testDec;
                    eliteD = testDec; nImproved = nImproved + 1;
                    if nImproved >= 3, break; end
                    continue;
                end

                testDec(j1) = max(lower(j1), eliteD(j1) - step1);
                testDec(j2) = min(upper(j2), eliteD(j2) + step2);
                testSol = Evaluate(Problem,testDec,eliteM,false);
                if Dominates(testSol,Population(idx))
                    Population(idx) = testSol; Dec(idx,:) = testDec;
                    eliteD = testDec; nImproved = nImproved + 1;
                    if nImproved >= 3, break; end
                end
            end
        end
    end
end

%% ====================== DIMENSIONAL CASCADE ======================
function [lockStatus,lockStamp] = CascadeCheck(lockStatus,lockStamp,Mask,Dec,FrontNo,Problem,delta,sepScore)
    eliteMask = Mask(FrontNo==1,:);
    eliteDec  = Dec(FrontNo==1,:);
    D = size(Mask,2);
    FE = Problem.FE;

    % Adaptive thresholds: tight clusters → aggressive, loose → conservative
    adapt = max(0, min(1, sepScore/8));  % 0 (hard) → 1 (easy)
    zeroFrac   = 0.04 + 0.04*(1-adapt);  % 4%→8% FE sustained inactivity
    zeroDelta  = 0.15 + 0.15*(1-adapt);  % 0.15→0.30 delta threshold

    for j = 1 : D
        if lockStatus(j) ~= 0, continue; end
        if Problem.encoding(j) == 4, continue; end
        vals = eliteDec(eliteMask(:,j), j);
        activeCount = sum(eliteMask(:,j));

        if delta > zeroDelta && activeCount == 0
            if lockStamp(j) == 0
                lockStamp(j) = FE;
            elseif FE - lockStamp(j) > Problem.maxFE * zeroFrac
                lockStatus(j) = -1;
            end
        else
            lockStamp(j) = 0;
        end

        % ---- Active-lock: consistently active + stable value ----
        if delta > 0.45 && activeCount == size(eliteMask,1) && numel(vals) >= 3
            if std(vals) / max(abs(mean(vals))+1e-12, 1e-6) < 0.05
                if lockStamp(j) == 0 || lockStatus(j) ~= 1
                    lockStamp(j) = FE;
                elseif FE - lockStamp(j) > Problem.maxFE * 0.08
                    lockStatus(j) = 1;
                end
            else
                lockStamp(j) = 0;
            end
        end
    end
end

%% ====================== UTILITY ======================
function Population = Evaluate(Problem,Dec,Mask,isBinary)
    if isBinary
        PopDec = double(Mask);
    else
        PopDec = Dec;
        PopDec(~Mask) = 0;
    end
    Population = Problem.Evaluation(PopDec);
end

function flag = Dominates(a,b)
    aObj = [a.obj, a.con];
    bObj = [b.obj, b.con];
    flag = all(aObj <= bObj) && any(aObj < bObj);
end

function Fit = CalFitness(Pop)
    PopObj = [Pop.objs, Pop.cons];
    N = size(PopObj,1);
    Dom = false(N);
    for i = 1:N-1
        for j = i+1:N
            k = any(PopObj(i,:)<PopObj(j,:))-any(PopObj(i,:)>PopObj(j,:));
            if k==1, Dom(i,j)=true; elseif k==-1, Dom(j,i)=true; end
        end
    end
    S = sum(Dom,2);
    R = zeros(1,N);
    for i=1:N, R(i)=sum(S(Dom(:,i))); end
    Dij = pdist2(PopObj,PopObj);
    Dij(logical(eye(N))) = inf;
    Dij = sort(Dij,2);
    Fit = R + 1./(Dij(:,floor(sqrt(N)))+2)';
end

function [Pop,DecOut,MaskOut,FrontNo,CrowdDis] = SPEA2Select(Pop,DecIn,MaskIn,N)
    [~,uni] = unique(Pop.objs,'rows');
    Pop   = Pop(uni);
    DecIn = DecIn(uni,:);
    MaskIn = MaskIn(uni,:);
    N = min(N,length(Pop));

    [FrontNo,MaxFNo] = NDSort(Pop.objs,N);
    Next = FrontNo < MaxFNo;

    PopObj = Pop.objs;
    fmax = max(PopObj(FrontNo==1,:),[],1);
    fmin = min(PopObj(FrontNo==1,:),[],1);
    PopObj = (PopObj-fmin)./(fmax-fmin+1e-12);

    Last = find(FrontNo == MaxFNo);
    del  = Truncate(PopObj(Last,:),length(Last)-N+sum(Next));
    Next(Last(~del)) = true;

    Pop    = Pop(Next);
    DecOut = DecIn(Next,:);
    MaskOut = MaskIn(Next,:) ~= 0;
    FrontNo = FrontNo(Next);
    CrowdDis = CrowdingDistance(Pop.objs,FrontNo);
end

function Del = Truncate(PopObj,K)
    Dist = pdist2(PopObj,PopObj);
    Dist(logical(eye(size(Dist)))) = inf;
    Del = false(1,size(PopObj,1));
    while sum(Del) < K
        Remain = find(~Del);
        Temp   = sort(Dist(Remain,Remain),2);
        [~,Rank] = sortrows(Temp);
        Del(Remain(Rank(1))) = true;
    end
end
