import sys,numpy as np; from PIL import Image
ims=[1-np.load(f).reshape(-1,int(n))[::-1] for f,n in zip(sys.argv[2::2],sys.argv[3::2])]
W=960; out=[np.array(Image.fromarray((i*255).astype('uint8')).resize((W,W*i.shape[0]//i.shape[1]))) for i in ims]
Image.fromarray(np.vstack([np.vstack([o,np.full((8,W),128,'uint8')]) for o in out])).save(sys.argv[1])
