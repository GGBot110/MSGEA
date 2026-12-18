function [OffDec,OffMask] = Operator_Sv(Problem,ParentDec,ParentMask,sv,delta,adapt,groupLabel,nGroups,groupSv,gProb,lockStatus)
    [N,D] = size(ParentDec);
    P1Mask = ParentMask(1:N/2,:);
    P2Mask = ParentMask(N/2+1:end,:);
    OffMask = P1Mask;

    halfN = N/2;
    freeMask = lockStatus == 0;
    for i = 1 : halfN
        if rand < gProb
            gIdx = randi(nGroups);
            gMembers = find(groupLabel == gIdx & freeMask);
            if isempty(gMembers), continue; end

            gSvVal = groupSv(gIdx);
            if gSvVal > 0.4
                inactive = gMembers(~OffMask(i, gMembers));
                if ~isempty(inactive)
                    frac = max(0.2, gSvVal);
                    nAct = min(numel(inactive), max(1, ceil(numel(inactive)*frac)));
                    actIdx = inactive(randperm(numel(inactive), nAct));
                    OffMask(i, actIdx) = 1;
                end
            elseif gSvVal < 0.15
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
    mutScale  = 2.0 - adapt;
    baseMutRate = mutScale / D;

    for i = 1 : N/2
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
