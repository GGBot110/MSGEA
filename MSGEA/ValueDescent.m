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

    sigma = 0.08 * max(0.005, 1-0.80*max(0,delta-0.2)/0.8);
    sigma = sigma * (1 + 0.6*log10(D/100));

    for e = 1 : numel(eliteIdx)
        idx    = eliteIdx(e);
        eliteD = Dec(idx,:);
        eliteM = Mask(idx,:);
        active = find(eliteM & lockStatus~=-1);
        if isempty(active), continue; end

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
