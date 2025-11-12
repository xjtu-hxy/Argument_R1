import re
import os
import datasets
from datasets import Dataset
from verl.utils.hdfs_io import copy, makedirs
import argparse
import tarfile
import os.path
import json
import re
from io import BytesIO
import numpy as np

def load_data(data_dir):
    with open(data_dir, 'r', encoding='utf-8') as f:
        all_data = f.readlines()
    new_all_data = []
    for data in all_data:
        if data != "":
            new_all_data.append({"title":data})
    return new_all_data

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local_dir', default='/home/UserLangYan/huangxiaoyong/Argument_R1/data')
    parser.add_argument('--hdfs_dir', default=None)
    parser.add_argument('--template_type', type=str, default='base')

    args = parser.parse_args()

    data_source = 'CMV'

    data_dir = '/home/UserLangYan/huangxiaoyong/debate_agenticrl/testdataset/en.txt'

    val_data = load_data(data_dir)

    val_dataset = Dataset.from_list(val_data)

    # add a row to each data item that represents a unique id
    def make_map_fn(split):

        def process_fn(example, idx):
            example['title'] = example['title'].strip()
            example['title'] = example['title'].replace("CMV:", "")
            # title = make_prefix(example, template_type=args.template_type)
            title = example['title']
            solution = {
                "target": example.get('selftext', ""),
                "title": example['title']
            }

            data = {
                "topic": str(title),
                "solution": solution
            }
            return data

        return process_fn

    val_dataset = val_dataset.map(function=make_map_fn('val'), with_indices=True)

    local_dir = args.local_dir
    val_dataset.to_parquet(os.path.join(local_dir, 'val.parquet'))
