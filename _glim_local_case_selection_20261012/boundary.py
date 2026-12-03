"""Local completion is a neutral return, never a document EOS prediction."""
from fractions import Fraction

def local_distribution(rule, observed_local_prefix, han_parent):
    if len(observed_local_prefix)>=len(rule.pattern):
        return {}
    distribution=rule.distribution(observed_local_prefix,han_parent)
    if None in distribution:
        raise ValueError('local rule must not emit document EOS')
    return distribution

def probability(observed_symbol, base_probability, local_distribution):
    if not local_distribution:
        return base_probability
    return (base_probability+local_distribution.get(observed_symbol,Fraction(0)))/2
