"""
build_final.py
==============
Multiple videos per label se proper training.

Folder structure:
    dataset/
        accident/  -> 00623.mp4, 00624.mp4 ...
        breathe/   -> 07676.mp4 ...
        ... etc

Run: python build_final.py
"""

import cv2, mediapipe as mp, numpy as np, pandas as pd
import os, pickle, sys
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import resample
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, GaussianNoise
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

DATASET_DIR     = "dataset"
MODEL_PATH      = "model/sign_model.h5"
OUTPUT_CSV      = "data/dataset_2hand.csv"
FRAMES_PER_VID  = 80
AUG_COPIES      = 20
NOISE           = 0.006

LABELS = ["accident","breathe","can","drink","family","go","help","lonely",
          "mother","now","store","support","we","what","who","wrong"]

os.makedirs("data", exist_ok=True)
os.makedirs("model", exist_ok=True)

detector = mp.solutions.hands.Hands(
    static_image_mode=False, max_num_hands=2,
    min_detection_confidence=0.30, min_tracking_confidence=0.30)

def get_feat(res):
    slots = {"Right": np.zeros(63,np.float32), "Left": np.zeros(63,np.float32)}
    if not res.multi_hand_landmarks: return None
    for i, hl in enumerate(res.multi_hand_landmarks):
        if i>=2: break
        side = res.multi_handedness[i].classification[0].label if res.multi_handedness else ("Right" if i==0 else "Left")
        slots[side] = np.array([[p.x,p.y,p.z] for p in hl.landmark],np.float32).flatten()
    f = np.concatenate([slots["Right"],slots["Left"]])
    return None if np.all(f==0) else f

def read_video(path, max_f=80):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened(): return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total==0: cap.release(); return []
    step = max(1, total//max_f)
    rows, fi = [], 0
    while cap.isOpened() and len(rows)<max_f:
        ret,frame = cap.read()
        if not ret: break
        fi+=1
        if fi%step!=0: continue
        for v in [frame, cv2.flip(frame,1),
                  cv2.convertScaleAbs(frame,alpha=1.4,beta=25),
                  cv2.convertScaleAbs(frame,alpha=0.75,beta=0)]:
            f = get_feat(detector.process(cv2.cvtColor(v,cv2.COLOR_BGR2RGB)))
            if f is not None: rows.append(f); break
    cap.release(); return rows

def augment(feat, n=20):
    out=[]
    r,l = feat[:63].reshape(21,3), feat[63:].reshape(21,3)
    for _ in range(n):
        rr,ll = r.copy(),l.copy()
        rr+=np.random.normal(0,NOISE,rr.shape).astype(np.float32)
        ll+=np.random.normal(0,NOISE,ll.shape).astype(np.float32)
        s=np.random.uniform(0.80,1.20); rr*=s; ll*=s
        dx,dy=np.random.uniform(-0.10,0.10),np.random.uniform(-0.10,0.10)
        rr[:,0]+=dx;rr[:,1]+=dy;ll[:,0]+=dx;ll[:,1]+=dy
        ang=np.random.uniform(-20,20)*np.pi/180
        ca,sa=np.cos(ang),np.sin(ang)
        for pts in [rr,ll]:
            if np.any(pts!=0):
                cx,cy=pts[0,0],pts[0,1]
                pts[:,0]-=cx;pts[:,1]-=cy
                x2=pts[:,0]*ca-pts[:,1]*sa; y2=pts[:,0]*sa+pts[:,1]*ca
                pts[:,0]=x2+cx;pts[:,1]=y2+cy
        if np.random.rand()<0.4: rr[np.random.choice(21,3,replace=False)]=0
        if np.random.rand()<0.4: ll[np.random.choice(21,3,replace=False)]=0
        out.append(np.concatenate([rr.flatten(),ll.flatten()]).astype(np.float32))
    return out

print("\n"+"="*60)
print("  STEP 1 — Extracting from videos")
print("="*60)

raw_X,raw_y,found,skipped=[],[],[],[]
for label in LABELS:
    ldir = os.path.join(DATASET_DIR, label)
    if not os.path.isdir(ldir):
        print(f"  WARNING  {label:<12} folder not found"); skipped.append(label); continue
    vids = sorted([os.path.join(ldir,f) for f in os.listdir(ldir) if f.lower().endswith(".mp4")])
    if not vids:
        print(f"  WARNING  {label:<12} no mp4 files"); skipped.append(label); continue
    frames=[]
    for vp in vids:
        frames.extend(read_video(vp, FRAMES_PER_VID))
    if len(frames)==0:
        print(f"  ERROR    {label:<12} 0 frames detected (corrupted?)"); skipped.append(label); continue
    found.append(label)
    for f in frames: raw_X.append(f); raw_y.append(label)
    print(f"  OK  {label:<12} {len(frames):>5} frames from {len(vids)} videos")

print(f"\n  Raw total: {len(raw_X)} | Labels OK: {len(found)} | Skipped: {skipped}")
if len(raw_X)<2 or len(found)<2:
    print("Not enough data — check DATASET_DIR"); sys.exit(1)

print("\n"+"="*60+"  STEP 2 — Augmenting")
X_aug,y_aug=[],[]
for feat,label in zip(raw_X,raw_y):
    X_aug.append(feat); y_aug.append(label)
    for a in augment(feat,AUG_COPIES): X_aug.append(a); y_aug.append(label)
X_aug=np.array(X_aug,np.float32); y_aug=np.array(y_aug)
print(f"  Augmented: {len(X_aug)} samples  ({AUG_COPIES}x)")
for lbl in found: print(f"    {lbl:<12}: {np.sum(y_aug==lbl)}")

rcols=[f"R_{c}{i}" for i in range(21) for c in "xyz"]
lcols=[f"L_{c}{i}" for i in range(21) for c in "xyz"]
pd.DataFrame(X_aug,columns=rcols+lcols).assign(label=y_aug).to_csv(OUTPUT_CSV,index=False)
print(f"  CSV saved -> {OUTPUT_CSV}")

print("\n"+"="*60+"  STEP 3 — Balancing")
le=LabelEncoder(); le.fit(found)
y_enc=le.transform(y_aug); n_cls=len(found)
max_c=max(int(np.sum(y_enc==i)) for i in range(n_cls))
X_bal,y_bal=[],[]
for i in range(n_cls):
    idx=np.where(y_enc==i)[0]
    if len(idx)==0: continue
    X_bal.append(X_aug[resample(idx,replace=True,n_samples=max_c,random_state=42)])
    y_bal.append(np.full(max_c,i))
X_bal=np.vstack(X_bal); y_bal=np.concatenate(y_bal)
print(f"  Balanced: {len(X_bal)} | Classes: {n_cls}")
pickle.dump(le, open("model/label_encoder.pkl","wb"))
open("labels.py","w").write(f"labels = {found}\n")
print(f"  labels.py -> {found}")

print("\n"+"="*60+"  STEP 4 — Training")
y_cat=to_categorical(y_bal,n_cls)
X_tr,X_te,y_tr,y_te=train_test_split(X_bal,y_cat,test_size=0.15,random_state=42,stratify=y_bal)
print(f"  Train:{len(X_tr)}  Test:{len(X_te)}")

model=Sequential([
    GaussianNoise(0.005,input_shape=(126,)),
    Dense(512,activation="relu"),BatchNormalization(),Dropout(0.45),
    Dense(512,activation="relu"),BatchNormalization(),Dropout(0.40),
    Dense(256,activation="relu"),BatchNormalization(),Dropout(0.35),
    Dense(128,activation="relu"),BatchNormalization(),Dropout(0.30),
    Dense(64, activation="relu"),Dropout(0.20),
    Dense(n_cls,activation="softmax"),
])
model.compile(Adam(0.001),"categorical_crossentropy",["accuracy"])
model.summary()

model.fit(X_tr,y_tr, validation_data=(X_te,y_te),
          epochs=300, batch_size=32,
          callbacks=[
              EarlyStopping(monitor="val_accuracy",patience=25,restore_best_weights=True,verbose=1),
              ReduceLROnPlateau(monitor="val_loss",factor=0.4,patience=10,min_lr=1e-7,verbose=1)
          ], verbose=1)

model.save(MODEL_PATH)
_,acc=model.evaluate(X_te,y_te,verbose=0)

print(f"\n{'='*60}")
print(f"  FINAL TEST ACCURACY : {acc*100:.1f}%")
print(f"  Model saved         : {MODEL_PATH}")
print(f"  Labels              : {found}")
print(f"{'='*60}")
if acc>=0.85: print("  85%+ achieved! Ready for real-time use.")
elif acc>=0.75: print("  75%+ — good. Lower confidence in app sidebar to 0.55.")
else: print("  Below 75% — run again, augmentation is random each time.")
print("\n  Run:  streamlit run app_final.py")
