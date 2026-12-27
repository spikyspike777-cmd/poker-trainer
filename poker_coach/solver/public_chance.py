"""Equal-inclusion sampling of public cards. No private hands or future information."""
from collections import Counter
import math
import statistics


def transition(board, card):
    """Public texture change, not a claim about a hidden player's actual nuts."""
    previous=[c.rank for c in board]; ranks=set(previous); r=card.rank
    suits=Counter(c.suit for c in board)
    def straight_flags(rs):
        rs=rs|({-1} if 12 in rs else set())
        return tuple(sum(i in rs for i in range(low,low+5)) for low in range(-1,9))
    before,after=straight_flags(ranks),straight_flags(ranks|{r})
    return (previous.count(r),suits[card.suit],max(after)-max(before),
            sum(a>=4 for a in after)-sum(b>=4 for b in before),
            r>max(ranks),r)


def texture_sample(board, deck, count, rng):
    """Uniform integer phase gives first-order probability k/N in unequal strata."""
    if not 1<=count<=len(deck):raise ValueError("Недопустимый размер выборки карт")
    ordered=sorted(deck,key=lambda c:(transition(board,c),rng.random()))
    n=len(ordered);phase=rng.randrange(n)
    return [ordered[(i*n+phase)//count] for i in range(count)]


def evidence(pilot, validation, pot):
    """Approximate simultaneous t intervals on independent seed replicates.

    This compares the pilot's EV winner against every legal alternative (not
    the most frequent action). It is not a game-theoretic convergence proof.
    """
    from scipy.stats import t
    key=lambda a:(a.kind,a.amount)
    top=sorted(pilot.actions,key=lambda a:-a.ev)
    leader=key(top[0]);others=[key(a) for a in top[1:]]
    info={"leader":leader,"n":len(validation),"comparisons":[]}
    if not others:return dict(info,status="один ход",gap=None,bound=None)
    if len(validation)<2:return dict(info,status="не хватает выборки",gap=None,bound=None)
    maps=[{key(row):row.ev for row in result.actions} for result in validation]
    if any(set(m)!=set([leader,*others]) for m in maps):
        return dict(info,status="деревья различаются",gap=None,bound=None)
    n=len(maps);scale=.01*pot
    critical=t.ppf(1-.05/(2*len(others)),df=n-1)
    for alternative in others:
        diff=[m[leader]-m[alternative] for m in maps]
        mid=statistics.mean(diff);half=float(critical)*statistics.stdev(diff)/math.sqrt(n)
        info["comparisons"].append(dict(alternative=alternative,mean=mid,half=half))
    pairs=info["comparisons"]
    worst=min(pairs,key=lambda x:x["mean"]-x["half"])
    if all(x["mean"]-x["half"]>scale for x in pairs):
        status="лидер по EV различим на контрольных выборках"
    elif all(x["mean"]-x["half"]>=-scale for x in pairs) and any(abs(x["mean"])+x["half"]<=scale for x in pairs):
        status="ходы близки"
    else:
        status="не хватает выборки"
    return dict(info,status=status,gap=worst["mean"],bound=worst["half"])


def river_cycles(deck, count, rng):
    """Cover every public card equally in both roles without using hole cards.

    On a randomly permuted 49-card ring, each nonzero offset is a bijection
    from turns to rivers. Choose only one orientation of each distance until
    all unordered runouts have appeared. Every ordered pair has the same
    inclusion probability count / 48, even for an odd number of rivers.
    """
    if len(deck) != 49 or not 1 <= count <= 48:
        raise ValueError("Нужны 49 карт после флопа и от 1 до 48 риверов")
    turns = list(deck)
    rng.shuffle(turns)
    offsets = [rng.choice((d, 49 - d)) for d in rng.sample(range(1, 25), 24)]
    offsets += [49 - d for d in offsets]
    return turns, [[turns[(i + d) % 49] for d in offsets[:count]] for i in range(49)]
