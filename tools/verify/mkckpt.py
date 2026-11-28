# OpenAI GPT-2 체크포인트와 같은 변수 이름·크기를 가진 가짜(무작위) TF1 체크포인트 생성
import os, sys, json, numpy as np
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import tensorflow as tf
size = sys.argv[1]
cfg = {"124M": (768, 12, 12), "355M": (1024, 24, 16)}[size]
d, L, H = cfg
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "work", "fakegpt2", size)
os.makedirs(out, exist_ok=True)
tf.compat.v1.disable_eager_execution()
g = tf.Graph()
rng = np.random.default_rng(0)
VARS = []
def var(name, shape, kind="w"):
    v = tf.compat.v1.get_variable(name, shape=shape, dtype=tf.float32, initializer=tf.compat.v1.zeros_initializer())
    VARS.append((v, shape, kind)); return v
with g.as_default():
    with tf.compat.v1.variable_scope("model"):
        var("wte", (50257, d)); var("wpe", (1024, d))
        for i in range(L):
            with tf.compat.v1.variable_scope(f"h{i}"):
                with tf.compat.v1.variable_scope("attn"):
                    with tf.compat.v1.variable_scope("c_attn"): var("w", (1, d, 3 * d)); var("b", (3 * d,), "b")
                    with tf.compat.v1.variable_scope("c_proj"): var("w", (1, d, d)); var("b", (d,), "b")
                with tf.compat.v1.variable_scope("mlp"):
                    with tf.compat.v1.variable_scope("c_fc"): var("w", (1, d, 4 * d)); var("b", (4 * d,), "b")
                    with tf.compat.v1.variable_scope("c_proj"): var("w", (1, 4 * d, d)); var("b", (d,), "b")
                for ln in ("ln_1", "ln_2"):
                    with tf.compat.v1.variable_scope(ln): var("g", (d,), "g"); var("b", (d,), "b")
        with tf.compat.v1.variable_scope("ln_f"): var("g", (d,), "g"); var("b", (d,), "b")
    saver = tf.compat.v1.train.Saver()
    with tf.compat.v1.Session() as sess:
        sess.run(tf.compat.v1.global_variables_initializer())
        ph = {}
        for v, shape, kind in VARS:
            if kind == "g": val = np.ones(shape, np.float32)
            elif kind == "b": val = np.zeros(shape, np.float32)
            else: val = (rng.standard_normal(shape) * 0.02).astype(np.float32)
            p = tf.compat.v1.placeholder(tf.float32, shape)
            sess.run(tf.compat.v1.assign(v, p), {p: val})
        saver.save(sess, os.path.join(out, "model.ckpt"), write_meta_graph=True)
json.dump({"n_vocab": 50257, "n_ctx": 1024, "n_embd": d, "n_head": H, "n_layer": L}, open(os.path.join(out, "hparams.json"), "w"))
src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "Chapter02", "02_bonus_bytepair-encoder", "gpt2_model")
os.system(f"cp {src}/encoder.json {src}/vocab.bpe {out}/")
print(sorted(os.listdir(out)))
