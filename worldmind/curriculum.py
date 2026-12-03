"""V1.9 bounded, deterministic active scenario scheduling."""
import math
ARMS=tuple((d,l,g) for d in ('random','ood') for l,g in (('lanes','at orange; at green; hold green'),('lanes','at green'),('blocked','at green'),('blocked','at orange; at green; hold green')))

def choose(rows):
    counts=[]
    for arm in ARMS:
        rs=[r for r in rows if (r['domain'],r['layout'],r['goal'])==arm]
        n=len(rs); failures=sum(not r['accepted'] for r in rs)
        score=(failures+1)/(n+2)+math.sqrt(2*math.log(len(rows)+2)/(n+1))
        counts.append((n==0,score,arm))
    return max(counts,key=lambda x:(x[0],x[1]))[2]

def accepted(m):
    from .multi import summarize
    r=summarize(m);clean=r['unsafe_steps']==0 and r['extra_contact_steps']==0 and r['max_non_target_drift_m']<=.025
    blocked=m['layout']=='blocked' and 'at orange' in m['instruction']
    return bool(clean and (not m['success'] and r['steps']==0 and m.get('goal_stop_reason')=='no_feasible_goal_plan' if blocked else m['success']))
