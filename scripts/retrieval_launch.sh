
file_path=Argument_R1/retriever_model
index_file=$file_path/e5_Flat.index
corpus_file=$file_path/wiki-18.jsonl
retriever_name=e5
retriever_path=Argument_R1/retriever_model/intfloat/e5-base-v2

python Argument_R1/scripts/retrieval_server.py --index_path $index_file \
                                            --corpus_path $corpus_file \
                                            --topk 3 \
                                            --retriever_name $retriever_name \
                                            --retriever_model $retriever_path \
                                            # --faiss_gpu
