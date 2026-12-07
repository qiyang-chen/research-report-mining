"""Versioned scientific definitions separate from operational workflow settings."""
import hashlib
import json

from .seasonality_data import validate_monthly
from .seasonality_study import COSTS, seasonality_pairs, seasonality_specs

OPERATIONS = {'synthetic_seasonality', 'seasonality_study'}


def research_contract(operation):
    from .monthly_operations import OPERATIONS as monthly_operations, scientific_spec
    if operation in monthly_operations:
        spec=scientific_spec(operation)
        digest=hashlib.sha256(json.dumps(spec,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
        return {'sha256':digest,'specification':spec}
    if operation not in OPERATIONS:
        raise ValueError('No registered research contract for this operation.')
    spec = {'schema_version': 1, 'contract_id': 'us_industry_calendar_seasonality_v1',
        'data_kind': 'synthetic' if operation == 'synthetic_seasonality' else 'public_us_industry_research_portfolios',
        'paper_reference': {'title': 'Seasonality in the Cross-Section of Stock Returns',
            'authors': ['Steven L. Heston', 'Ronnie Sadka'], 'publication_year': 2008,
            'url': 'https://doi.org/10.1016/j.jfineco.2007.02.003',
            'method_document': 'https://w4.stern.nyu.edu/finance/docs/pdfs/Seminars/063f-sadka.pdf',
            'method_version': 'October 2006 author draft, section 2 / annual versus nonannual lag mechanism'},
        'fidelity': 'Project industry-portfolio adaptation, not replication of original stock deciles.',
        'universe': '49 published U.S. industry portfolios; no point-in-time individual-stock universe certification.',
        'price_basis': 'Official monthly total returns; published monthly RF subtracted from funded book returns.',
        'lookback_months_maximum': 240, 'minimum_return_availability_lag_months': 2,
        'direction': 'Long high signal, short low signal; nonannual-return control is predeclared reversal.',
        'definitions': seasonality_specs(), 'primary_reference': 'momentum_12_2',
        'primary_candidate': 'momentum_seasonal_blend', 'fixed_contrasts': [list(p) for p in seasonality_pairs()],
        'construction': 'Average ranks after 12-decimal score rounding; gross one relative to pretrade NAV. Residual weights remain residuals without re-ranking.',
        'costs': {k: {'trade_bps':v[0], 'annual_short_borrow_bps':v[1]} for k,v in COSTS.items()},
        'quality_gate': {'missing_return_cells_allowed': 0, 'missing_calendar_months_allowed': 0,
                         'forward_fill_allowed': False, 'post_outcome_row_filtering_allowed': False},
        'validation_status': 'research_proxy_not_promoted_to_production_alpha'}
    digest = hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    return {'sha256': digest, 'specification': spec}


def validate_research_coverage(frame, operation):
    if operation not in OPERATIONS:
        raise ValueError('Unknown research coverage contract.')
    validate_monthly(frame)
    dates = frame.index
    dev = int(((dates >= '1990-01') & (dates < '2017-01')).sum())
    evaluation = int((dates >= '2017-01').sum())
    if dev != 324 or evaluation < 24:
        raise ValueError('Coverage gate requires 324 development and at least 24 evaluation months.')
    return {'schema_version': 1, 'status': 'passed', 'basis': 'published_monthly_return_cells_not_individual_stock_eligibility',
        'input_months': len(frame), 'input_columns': frame.shape[1], 'industry_return_cells': len(frame)*49,
        'missing_return_cells': 0, 'missing_calendar_months': 0, 'filled_cells': 0, 'filtered_outcome_rows': 0,
        'warmup_months': 240, 'unused_predevelopment_months': len(frame)-240-dev-evaluation,
        'development_months': dev, 'evaluation_months': evaluation,
        'source_first': str(dates[0]), 'source_last': str(dates[-1]),
        'limitations': ['Complete aggregate data does not establish historical release availability, constituent completeness or capacity.']}
