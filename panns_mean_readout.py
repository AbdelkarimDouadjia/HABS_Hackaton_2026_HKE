"""Use the verified acoustic regression/prior procedure on frozen CNN14 views."""
import acoustic_mean_readout as reference

personal, previous = reference.personal, reference.previous
key_sha, video_keys, STYLES = reference.key_sha, reference.video_keys, reference.STYLES
NAMES = {name: name.replace('acoustic_', 'panns_').replace('_sequence_', '_tags_').replace('_mean_', '_embedding_')
    for name in reference.MEANS}
INVERSE = {value: key for key, value in NAMES.items()}
MEANS = {NAMES[name]: None if spec is None else (spec[0], 'embedding' if spec[1] == 'mean' else 'tags', spec[2])
    for name, spec in reference.MEANS.items()}


def bound_arrays(arrays):
    # The immutable procedure calls its second numeric view sequence; here it is the527AudioSet tags.
    return {'mean': arrays['embedding'], 'sequence': arrays['tags'], 'available': arrays['available']}


def fit_means(train, hidden, arrays):
    raw, available = reference.fit_means(train, hidden, bound_arrays(arrays))
    return {NAMES[name]: value for name, value in raw.items()}, {NAMES[name]: value for name, value in available.items()}


def fit_bank(train, hidden, arrays):
    bank, diagnostic = reference.fit_bank(train, hidden, bound_arrays(arrays))
    diagnostic['models'] = {NAMES[name]: value for name, value in diagnostic['models'].items()}
    return {NAMES[name]: value for name, value in bank.items()}, diagnostic


def predictions(ordered, positions, bank):
    original = reference.predictions(ordered, positions, {INVERSE[name]: value for name, value in bank.items()})
    return {NAMES[head.rsplit('__', 1)[0]] + '__' + head.rsplit('__', 1)[1]: value for head, value in original.items()}
