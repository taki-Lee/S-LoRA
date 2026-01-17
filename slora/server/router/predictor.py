import transformers
import torch
import numpy as np
from slora.utils.infer_utils import calculate_time, use_stream, TORCH_STREAMS, stream_wrapper, use_random_recovery





class Predictor:
    def __init__(self, model_dir, bucket_max_output_length, bucket_num):
        print("=====Predictor infomation=====")
        print("predictor_path:", model_dir)
        print("bucket_max_output_length:", bucket_max_output_length)
        print("bucket_num:", bucket_num)
        self.MAX_OUTPUT_LENGTH = bucket_max_output_length
        self.BUCKET_NUM = bucket_num
        self.PER_BUCKET_LENGTH = self.MAX_OUTPUT_LENGTH // self.BUCKET_NUM

        self.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
        self.model = self.load_predictor(model_dir)
        self.correct = 0
        self.wrong = 0
        self.truth_buckets = [0] * self.BUCKET_NUM
        self.predict_buckets = [0] * self.BUCKET_NUM
        self.stream = TORCH_STREAMS[0]
        self.use_stream = use_stream()
        self.use_random_predict = use_random_recovery()


    def load_predictor(self, model_dir):
        num_labels = self.BUCKET_NUM
        labels = range(self.BUCKET_NUM)
        label2id, id2label = dict(), dict()
        for i, label in enumerate(labels):
            label2id[label] = str(i)
            id2label[str(i)] = label
        model = transformers.AutoModelForSequenceClassification.from_pretrained(
            model_dir,
            num_labels=num_labels,
            id2label=id2label,
            label2id=label2id,
            cache_dir=None,
        )
        model.to(self.device)
        return model

    # @calculate_time(show=True, min_cost_ms=0.01)
    def predict(self, input_ids, output_len):
        if self.use_random_predict:
            return self._random_predict(input_ids, output_len)
            
        else:
            return self._predict(input_ids, output_len)

    def _random_predict(self, input_ids, output_len):
        pre_label = np.random.randint(0, self.BUCKET_NUM)
        tru_label = output_len//self.PER_BUCKET_LENGTH
        self.truth_buckets[tru_label] += 1
        self.predict_buckets[pre_label] += 1
        if tru_label == pre_label:
            self.correct += 1
        else:
            self.wrong += 1
        return (pre_label + 1) * self.PER_BUCKET_LENGTH

    def _predict(self, input_ids, output_len):
        if self.use_stream:
            with torch.cuda.stream(self.stream):
                with torch.no_grad():
                    i = torch.tensor(input_ids, device=self.device)
                    # bert hidden layer is 512 or 768
                    output_ids = self.model(i[:512].unsqueeze(0)).logits
        else:
            with torch.no_grad():
                i = torch.tensor(input_ids, device=self.device)
                # bert hidden layer is 512 or 768
                output_ids = self.model(i[:512].unsqueeze(0)).logits
        
        pre_label = np.argmax(output_ids.detach().cpu().numpy())
        tru_label = output_len//self.PER_BUCKET_LENGTH
        self.truth_buckets[tru_label] += 1
        self.predict_buckets[pre_label] += 1
        if tru_label == pre_label:
            self.correct += 1
        else:
            self.wrong += 1
        # print(output_ids.squeeze())
        return (pre_label + 1) * self.PER_BUCKET_LENGTH
    
    def cal_accuracy(self):
        if self.correct + self.wrong == 0:
            return None
        # print('truth_buckets:', self.truth_buckets)
        # print('predi_buckets:',self.predict_buckets)
        return float(self.correct) / (self.correct + self.wrong)