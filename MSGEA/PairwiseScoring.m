function [pv,lockStatus,lockStamp] = PairwiseScoring(Problem,Population,Dec,Mask,pv,isBinary,nPairs,lockStatus,lockStamp)
    nPairs = max(nPairs, ceil(Problem.D/10));
    if Problem.FE + nPairs >= Problem.maxFE, return; end
    free = find(lockStatus == 0);
    if numel(free) < 4, return; end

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
        else
            pv(a) = pv(a)*1.08; pv(b) = pv(b)*1.08;
        end
        if r >= 20 && pv(a) > 2*median(pv) && pv(b) > 2*median(pv)
            lockStatus([a,b]) = -1;
            lockStamp([a,b])  = Problem.FE;
        end
    end
end
