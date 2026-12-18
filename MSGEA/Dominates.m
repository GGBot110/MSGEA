function flag = Dominates(a,b)
    aObj = [a.obj, a.con];
    bObj = [b.obj, b.con];
    flag = all(aObj <= bObj) && any(aObj < bObj);
end
