function Population = Evaluate(Problem,Dec,Mask,isBinary)
    if isBinary
        PopDec = double(Mask);
    else
        PopDec = Dec;
        PopDec(~Mask) = 0;
    end
    Population = Problem.Evaluation(PopDec);
end
