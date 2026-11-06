"""Reuse weighted acoustic Ridge and matching personal priors on fixed affect views."""
import acoustic_mean_readout as reference

personal, previous = reference.personal, reference.previous
key_sha, video_keys, STYLES = reference.key_sha, reference.video_keys, reference.STYLES
NAMES = {name: name.replace('acoustic_', 'affect_') for name in reference.MEANS}
INVERSE = {value: key for key, value in NAMES.items()}
MEANS = {NAMES[name]: spec for name, spec in reference.MEANS.items()}


def fit_means(train, hidden, arrays):
    raw, available = reference.fit_means(train, hidden, arrays)
    return {NAMES[name]: value for name, value in raw.items()}, {NAMES[name]: value for name, value in available.items()}


def fit_bank(train, hidden, arrays):
    bank, diagnostic = reference.fit_bank(train, hidden, arrays)
    diagnostic['models'] = {NAMES[name]: value for name, value in diagnostic['models'].items()}
    return {NAMES[name]: value for name, value in bank.items()}, diagnostic


def predictions(ordered, positions, bank):
    result = reference.predictions(ordered, positions, {INVERSE[name]: value for name, value in bank.items()})
    return {NAMES[name.rsplit('__', 1)[0]] + '__' + name.rsplit('__', 1)[1]: value for name, value in result.items()}
