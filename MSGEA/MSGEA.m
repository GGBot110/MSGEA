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

            [pv,InitDec,InitMask,InitPop] = PriorScan(Problem,isBinary);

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

            nGroups = min(max(ceil(D/50), 3), 15);
            [~,pvOrder] = sort(pv);
            groupLabel = zeros(1, D);
            groupSize  = ceil(D / nGroups);
            for g = 1 : nGroups
                startIdx = (g-1)*groupSize + 1;
                endIdx   = min(g*groupSize, D);
                groupLabel(pvOrder(startIdx:endIdx)) = g;
            end

            sv             = zeros(1,D);
            lastEliteCount = 0;
            lockStatus     = zeros(1,D);
            lockStamp      = zeros(1,D);
            groupSv        = zeros(1, nGroups);
            groupProb      = 0.25;
            dFrac          = min(1, (D-100)/900);
            pcvsFreq       = 0.065 - 0.025*dFrac;
            edvdFreq       = 0.14 - 0.06*dFrac;
            edvdFrac       = 0.35 + 0.25*dFrac;
            pcvsNextFE     = Problem.FE + Problem.maxFE * pcvsFreq;
            edvdNextFE     = Problem.FE + Problem.maxFE * edvdFreq;
            lockCheckFE    = Problem.FE + Problem.maxFE * 0.10;
            pvSorted = sort(pv);
            nEdge = ceil(D*0.2);
            sepScore = (mean(pvSorted(end-nEdge+1:end)) - mean(pvSorted(1:nEdge))) / max(std(pv),1e-12);
            adapt = max(0, min(1, sepScore/5));
            pcvsFreq  = pcvsFreq * (0.5 + 0.5*adapt);
            edvdFreq  = edvdFreq * (0.5 + 0.5*adapt);
            edvdFrac  = edvdFrac * (0.5 + 0.5*adapt);

            USE_PCVS = true;  USE_EDVD = true;

            while Algorithm.NotTerminated(Population)
                delta = Problem.FE / Problem.maxFE;
                MatingPool = TournamentSelection(2,2*Problem.N,FrontNo,-CrowdDis);
                FirstMask  = Mask(FrontNo==1,:);
                FirstDec   = Population(FrontNo==1).decs;
                FirstFit   = CalFitness(Population(FrontNo==1));

                fv = std(FirstDec,0,1);
                fv(:,Problem.encoding==4) = sum(FirstMask(:,Problem.encoding==4),1);

                w = 1 ./ max(FirstFit, 0.01);
                w = w / sum(w);
                svNew = w * FirstMask;
                tempNum = size(FirstMask,1);
                sv = (lastEliteCount/(lastEliteCount+tempNum))*sv + ...
                     (tempNum/(lastEliteCount+tempNum))*svNew;
                lastEliteCount = tempNum;

                if delta < 0.618
                    pv = pv .* (1 - sv) * sqrt(delta) + pv;
                    pv = pv / (median(pv) + 1e-12);
                end

                freeMaskForGroup = lockStatus == 0;
                for g = 1 : nGroups
                    gMembers = find(groupLabel == g & freeMaskForGroup);
                    if ~isempty(gMembers)
                        groupSv(g) = mean(sv(gMembers));
                    end
                end

                ParentDec  = Dec(MatingPool,:);
                ParentMask = Mask(MatingPool,:);
                gProb = groupProb * (1 - delta*0.5);
                if rand < 1/(1+exp(20*(delta-0.5)))
                    [~,OffMask] = Operator_PvFv(Problem,ParentDec,ParentMask,pv,fv,delta,groupLabel,nGroups,groupSv,gProb,lockStatus);
                else
                    [~,OffMask] = Operator_Sv(Problem,ParentDec,ParentMask,sv,delta,adapt,groupLabel,nGroups,groupSv,gProb,lockStatus);
                end

                if ~isBinary
                    OffDec = RealVariation(Problem,ParentDec,OffMask,lockStatus);
                else
                    OffDec = double(OffMask);
                end

                Offspring = Evaluate(Problem,OffDec,OffMask,isBinary);
                [Population,Dec,Mask,FrontNo,CrowdDis] = SPEA2Select(...
                    [Population,Offspring],[Dec;OffDec],[Mask;OffMask],Problem.N);

                if USE_PCVS && ~isBinary && Problem.FE >= pcvsNextFE
                    pcvsNextFE = Problem.FE + Problem.maxFE * pcvsFreq;
                    [pv,lockStatus,lockStamp] = PairwiseScoring(...
                        Problem,Population,Dec,Mask,pv,isBinary,nPairs,lockStatus,lockStamp);
                end

                if USE_EDVD && ~isBinary && delta > 0.25 && Problem.FE >= edvdNextFE
                    edvdNextFE = Problem.FE + Problem.maxFE * edvdFreq;
                    [Population,Dec] = ValueDescent(Problem,Population,Dec,Mask,lockStatus,edvdFrac);
                    FrontNo = NDSort(Population.objs,inf);
                    CrowdDis = CrowdingDistance(Population.objs,FrontNo);
                end

                if Problem.FE >= lockCheckFE
                    lockCheckFE = Problem.FE + Problem.maxFE * 0.10;
                    [lockStatus,lockStamp] = CascadeCheck(...
                        lockStatus,lockStamp,Mask,Dec,FrontNo,Problem,delta,sepScore);
                end

            end
        end
    end
end
