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
