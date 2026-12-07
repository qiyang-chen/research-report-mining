"""Explicit operation metadata; configuration never names Python callables."""
from copy import deepcopy

_OPERATIONS = {
    'synthetic_seasonality': {'input': False, 'parameters': ['seed','bootstrap_repeats'], 'default_repeats':1999,
                             'output_kind':'industry_seasonality_study', 'network':False},
    'seasonality_study': {'input':False, 'parameters':['bootstrap_repeats'], 'default_repeats':1999,
                         'output_kind':'industry_seasonality_study', 'network':True},
    'verify_study': {'input':True, 'parameters':[], 'output_kind':'verification_summary', 'network':False},
    'factor_mixture': {'input':True, 'input_kind':'factor_mixture_study', 'parameters':['bootstrap_repeats'],
                       'default_repeats':999, 'output_kind':'factor_mixture_study', 'network':False},
    'size_momentum': {'input':True, 'input_kind':'size_momentum_study', 'parameters':['bootstrap_repeats'],
                      'default_repeats':999, 'output_kind':'size_momentum_study', 'network':False},
    'size_hedge': {'input':True, 'input_kind':'size_momentum_study', 'parameters':['bootstrap_repeats'],
                  'default_repeats':999, 'output_kind':'size_momentum_hedge_study', 'network':False},
    'hedge_controls': {'input':True, 'input_kind':'size_momentum_study', 'parameters':['bootstrap_repeats'],
                      'default_repeats':4999, 'output_kind':'hedge_static_control_study', 'network':False},
}


def operation_registry():
    return deepcopy(_OPERATIONS)


def operation_spec(name):
    if not isinstance(name,str) or name not in _OPERATIONS:
        raise ValueError('Workflow operation is not allowlisted.')
    return deepcopy(_OPERATIONS[name])
