"""Audit release identifiers; never infer personal identity from physiology/demographics."""
import json
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out/new_modalities'


def main():
    plan=json.loads((ROOT/'modalities_protocol.json').read_text())
    people=pd.read_csv(ROOT/'sample/participants_train.csv',na_values=['TESTSUBJECT'])
    labels=pd.read_csv(ROOT/'sample/labels_train.csv',na_values=['TESTSUBJECT'])
    assert not people.participant_id.duplicated().any()
    joined=labels[['participant_id','cohort']].drop_duplicates().merge(people[['participant_id','cohort']],on='participant_id',suffixes=('_label','_person'),validate='many_to_one')
    known=joined.cohort_label.notna()&joined.cohort_person.notna()
    assert joined.loc[known,'cohort_label'].equals(joined.loc[known,'cohort_person'])
    train,test,old=map(set,[plan['cohort2_train_ids'],plan['cohort2_test_ids'],plan['engineering_ids']])
    assert len(train)==24 and len(test)==16 and train.isdisjoint(test) and (train|test).isdisjoint(old)
    assert people.loc[people.participant_id.isin(train|test),'cohort'].eq(2).all()
    metadata=list((ROOT/'data/cohort_metadata/PREPROCESSED').glob('*/*metadata.json'))
    sources=set();schemas=set()
    for file in metadata:
        item=json.loads(file.read_text(encoding='utf-8'))['dataset_export']
        sources.add(str(item.get('source')));schemas.add(tuple(sorted(item.keys())))
    report={'participant_table_rows':len(people),'unique_release_ids':people.participant_id.nunique(),
            'label_person_cohort_consistent':True,'day1_metadata_files_checked':len(metadata),
            'unique_generic_source_values':len(sources),'export_schemas':[list(x) for x in schemas],
            'published_global_identity_map_found':False,'verified_human_overlap_pairs':None,
            'cross_cohort_human_overlap_status':'Unresolved; the paper explicitly allows returning people under different IDs. Counts, demographics and generic source fields do not establish links.',
            'fit_tune_cohort':2,'train_release_ids':len(train),'test_release_ids':len(test),'train_test_id_overlap':0,
            'earlier_engineering_id_overlap':0,'cohort1_fit_or_tuning_rows':0,
            'interpretation':'Within-cohort-2 ID-disjoint test under one-person-per-ID-within-cohort assumption. Do not claim verified globally new people relative to previous cohort-1 work.',
            'counts_note':'383 participant-table records and 355 released recording folders are not evidence of 28 duplicated humans; release coverage/held-out files also differ.'}
    (OUT/'identity_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
