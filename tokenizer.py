
import heapq
import itertools
import re
import unicodedata
from pathlib import Path

from patterns import SPLIT_PATTERN


def get_stats(chunks,counts=None):
    counts = {} if counts is None else counts
    for chunk in chunks:
        for pair in itertools.pairwise(chunk):
            counts[pair] = counts.get(pair, 0) + 1
    return counts

def merge(ids, pair, rep):
    new_ids=[]
    i=0
    while i < len(ids):
        if i< len(ids)-1 and ids[i]==pair[0] and ids[i+1]==pair[1]:
            new_ids.append(rep)
            i+=2
        else:
            new_ids.append(ids[i])
            i+=1
    return new_ids


class Tokenizer:
    def __init__(self):
        self.merges={}
        self.vocabs={idx:bytes([idx]) for idx in range(256)}
        self.ch_to_id={chr(i):i for i in range(128)}
        i=256
        for cp in range(0x1200, 0x137C +1 ):
            ch=chr(cp)
            if unicodedata.category(ch)=="Cn":
                continue
            else:
                self.vocabs[i]=ch.encode("utf-8")
                self.ch_to_id[ch]= i
                i+=1
        self.base_vocab_size=len(self.vocabs)
        self.special_tokens = {}
        self.inverse_special_tokens = {}
        self.special_pattern = None


    def _text_to_base_ids(self, text):
        ids=[]
        for ch in text:
                if ch in self.ch_to_id:
                    ids.append(self.ch_to_id[ch])
                else:
                    ids.extend(ch.encode("utf-8"))
        return ids

    def train(self, texts, vocab_size, verbose=True, min_freq=2):
            assert vocab_size > self.base_vocab_size, f"vocab_size must be at least {self.base_vocab_size + 1} (base tokens)."
            num_merges=vocab_size - self.base_vocab_size  

            self.merges={}
            self.vocabs={
                idx: tok_bytes
                for idx, tok_bytes in self.vocabs.items()
                if idx < self.base_vocab_size or idx in self.inverse_special_tokens
            }

            if isinstance(texts, str):
                texts=(texts,)
            raw_counts={}
            for text in texts:
                chunks=re.finditer(SPLIT_PATTERN, text)
                for match in chunks:
                    chunk=match.group()
                    raw_counts[chunk]= raw_counts.get(chunk, 0) +1
            words=[]
            freqs=[] 
            for chunk, freq in raw_counts.items():
              if freq>=min_freq:
                ids=self._text_to_base_ids(chunk)
                if len(ids)>=2:
                    words.append(ids)
                    freqs.append(freq)
            del raw_counts

            pair_counts={}
            pair_words={} # this is just a map in which word a pair exists so i do not waste look up time

            for w_id, wl in enumerate(words):
                for pair in itertools.pairwise(wl):
                    pair_counts[pair]=pair_counts.get(pair, 0) + freqs[w_id]
                    if pair in pair_words:
                        pair_words[pair].add(w_id)
                    else:
                        pair_words[pair]= {w_id}

            heap=[(-cnt, pair) for pair, cnt in pair_counts.items()]
            heapq.heapify(heap)

            for i in range(num_merges):
                pair=None
                while heap:
                    neg_cnt, candidate=heapq.heappop(heap)
                    actual=pair_counts.get(candidate, 0)
                    if actual == -neg_cnt and actual>=2:
                        pair=candidate
                        best_count=actual
                        break
                if pair is None:
                    break
                    
                idx= self.base_vocab_size + i
                affected_words=pair_words.pop(pair, ()) # the changed words ids
                dirty_pair=set()
                for w_id in affected_words:
                    old_ids=words[w_id]
                    freq=freqs[w_id]
                    new_ids=merge(old_ids, pair, idx)
                    words[w_id]=new_ids
                    for old_p in itertools.pairwise(old_ids):
                        if old_p!= pair: 
                            pair_counts[old_p]-=freq  # this the word changed, so must subtract its contribution to all previous pairs around the merged pair in the word.
                            pair_words[old_p].discard(w_id) # since the word changed, all the pairs thinking they were in that word must remove their reference.
                            dirty_pair.add(old_p)

                    for new_p in itertools.pairwise(new_ids):
                        pair_counts[new_p]=pair_counts.get(new_p, 0) +freq
                        if new_p in pair_words:
                          pair_words[new_p].add(w_id)
                        else:
                            pair_words[new_p]={w_id}
                        dirty_pair.add(new_p)
                pair_counts.pop(pair, None) # remove the merged pair from our pair_counts dict
                for p in dirty_pair:
                    count = pair_counts.get(p, 0)

                    if count <= 0:
                        pair_counts.pop(p, None)
                        pair_words.pop(p, None)

                    elif count >= 2:
                        heapq.heappush(heap, (-count, p))

                self.merges[pair]=idx
                self.vocabs[idx]=self.vocabs[pair[0]]+ self.vocabs[pair[1]]
                if verbose and ((i + 1) % 50 == 0 or i == num_merges - 1):
                     print(f"Merge {i+1}/{num_merges}: {pair} -> {idx} ({self.vocabs[idx]!r}) had {best_count} occurrences")

    def encode(self, text, allowed_special=None):

        if not self.special_pattern or allowed_special is None:
            return self._encode_ordinary(text)
        tokens=[]
        parts=re.split(self.special_pattern, text)

        for part in parts:
            if part in self.special_tokens:
                tokens.append(self.special_tokens[part])
            else:
                tokens.extend(self._encode_ordinary(part))
        return tokens

    def decode(self, flat_ids):
        raw_byte=b"".join(self.vocabs.get(id_, b'?') for id_ in flat_ids)
        return raw_byte.decode("utf-8", errors="replace")
        
    def register_special_tokens(self,special_tokens):
        self.special_tokens=special_tokens
        self.inverse_special_tokens={v:k for k,v in special_tokens.items()}

        if special_tokens:
            for token_str, token_id in special_tokens.items():
                self.vocabs[token_id]=token_str.encode("utf-8")
            # just preparing where to split and the brackets are to return the mathes too, since by defualt split removes them.
            pattern = "(" + "|".join(re.escape(k) for k in special_tokens) + ")"
            self.special_pattern=re.compile(pattern)
        else:
            self.special_pattern=None

    def _encode_ordinary(self, text):
        chunks = re.findall(SPLIT_PATTERN, text)
        chunk_ids = [self._text_to_base_ids(chunk) for chunk in chunks]

        while True:
            stats = get_stats(chunk_ids)
            if not stats:
                break
            pair = min(stats.keys(), key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            chunk_ids = [merge(chunk, pair, self.merges[pair]) for chunk in chunk_ids]

        return [id_ for chunk in chunk_ids for id_ in chunk]

    def save(self, file_prefix):
        parent=Path(__file__).resolve().parent
        model_path=parent/"data"/f"{file_prefix}.model"
        vocab_path=parent/"data"/f"{file_prefix}.vocab"
        model_path.parent.mkdir(parents=True, exist_ok=True)

        with open(model_path, 'w', encoding="utf-8") as f_m:
            f_m.write("bpe_model v2\n")
            f_m.write(f"{len(self.special_tokens)}\n")
            f_m.writelines(f"{token}  {idx}\n" for token, idx in self.special_tokens.items())
            f_m.write(f"{self.base_vocab_size-256}\n")
            f_m.writelines(f"{self.vocabs[i].hex()}\n" for i in range(256, self.base_vocab_size))
            f_m.writelines(f"{p0}  {p1}\n" for p0,p1 in self.merges)

        with open(vocab_path, 'w', encoding="utf-8") as f_v:
            f_v.write("bpe_vocab v2\n")
            for idx, token_bytes in sorted(self.vocabs.items()):
                rendered=token_bytes.decode("utf-8", errors="replace")
                f_v.write(f"[{idx}]  {token_bytes!r} -> {rendered}\n")
            

    def load(self,model_path):
            model_path=Path(model_path)
            assert model_path.exists(), f"model file not found at {model_path}"

            # reset all states, so reloading into an existing Tokenizer never leaks old merges/specials.
            self.vocabs={idx: bytes([idx]) for idx in range(256)}
            self.ch_to_id={chr(idx): idx for idx in range(128)}
            self.merges={}
            self.special_tokens={}
            self.inverse_special_tokens={}
            self.special_pattern=None
            with open(model_path, 'r', encoding="utf-8") as f_m:
                head=f_m.readline().strip()
                assert head =="bpe_model v2", "Invalid model file header!"
                special_num=int(f_m.readline().strip())
               
                special_tokens={}
                for _ in range(special_num):
                    token,idx=f_m.readline().strip().split()
                    special_tokens[token]=int(idx)
                if special_tokens:
                    self.register_special_tokens(special_tokens)
                k=int(f_m.readline().strip())
                idx=256

                for _ in range(k):
                    ch=f_m.readline().strip()
                    id_bytes=bytes.fromhex(ch)
                    self.vocabs[idx]=id_bytes
                    ch=id_bytes.decode("utf-8")
                    self.ch_to_id[ch]=idx
                    idx+=1
                self.base_vocab_size=256+k

                for line in f_m:
                    line= line.strip()
                    if not line:
                        continue
                    p0,p1=map(int, line.split())
                    self.merges[(p0,p1)]=idx
                    self.vocabs[idx]=self.vocabs[p0] + self.vocabs[p1]
                    idx+=1

