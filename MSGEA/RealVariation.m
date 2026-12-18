function OffDec = RealVariation(Problem,ParentDec,OffMask,lockStatus)
    P1 = ParentDec(1:floor(end/2),:);
    P2 = ParentDec(floor(end/2)+1:floor(end/2)*2,:);
    [N,D] = size(P1);
    delta = Problem.FE / Problem.maxFE;

    dSlow  = 1 - 0.20*min(1,(D-100)/900);
    disC   = 20 + 80*delta^2 * dSlow;
    disM   = disC;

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

    for i = 1 : N
        OffDec(i,lockStatus==-1) = 0;
    end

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

    for i = 1 : N
        OffDec(i,lockStatus==-1) = 0;
    end

    OffDec = min(max(OffDec,Lower),Upper);
end
