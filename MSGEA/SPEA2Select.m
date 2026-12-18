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
