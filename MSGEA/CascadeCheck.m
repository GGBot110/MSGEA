function [lockStatus,lockStamp] = CascadeCheck(lockStatus,lockStamp,Mask,Dec,FrontNo,Problem,delta,sepScore)
    eliteMask = Mask(FrontNo==1,:);
    eliteDec  = Dec(FrontNo==1,:);
    D = size(Mask,2);
    FE = Problem.FE;

    adapt = max(0, min(1, sepScore/8));
    zeroFrac   = 0.04 + 0.04*(1-adapt);
    zeroDelta  = 0.15 + 0.15*(1-adapt);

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
