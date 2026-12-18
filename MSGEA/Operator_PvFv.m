function [OffDec,OffMask] = Operator_PvFv(Problem,ParentDec,ParentMask,pv,fv,delta,groupLabel,nGroups,groupSv,gProb,lockStatus)
    [N,D] = size(ParentDec);
    P1Mask = ParentMask(1:N/2,:);
    P2Mask = ParentMask(N/2+1:end,:);
    OffMask = P1Mask;

    halfN = N/2;
    freeMask = lockStatus == 0;
    globalPvMedian = median(pv(freeMask));
    for i = 1 : halfN
        if rand < gProb
            gIdx = randi(nGroups);
            gMembers = find(groupLabel == gIdx & freeMask);
            if isempty(gMembers), continue; end

            gPv = mean(pv(gMembers));
            if gPv < globalPvMedian
                inactive = gMembers(~OffMask(i, gMembers));
                if ~isempty(inactive)
                    frac = 0.3 + 0.3*rand;
                    nAct = min(numel(inactive), max(1, ceil(numel(inactive)*frac)));
                    actIdx = inactive(randperm(numel(inactive), nAct));
                    OffMask(i, actIdx) = 1;
                end
            else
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

    for i = 1 : N/2
        if ~any(OffMask(i,:))
            [~,best] = min(pv);
            OffMask(i,best) = 1;
        end
    end
    OffDec = [];
end
