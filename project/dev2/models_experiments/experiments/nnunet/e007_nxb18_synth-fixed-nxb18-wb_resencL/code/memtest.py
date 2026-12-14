"""GPU memory / speed of one e007 training step (ResEnc L, whole-image patch, batch 1) on random data.

Same network, AMP (fp16 autocast), Dice+CE with deep supervision and SGD as nnU-Net, cudnn.benchmark on.
Prints time and peak memory per iteration (the first one includes the cudnn benchmark, ~450 s).
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=<gpu> python code/memtest.py 384x512x448
Results 2026-12-08: NOTES.md.
"""
import sys, time, torch
torch.backends.cudnn.benchmark=True
from nnunetv2.training.loss.compound_losses import DC_and_CE_loss
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss
import numpy as np
from dynamic_network_architectures.architectures.unet import ResidualEncoderUNet
ps = tuple(int(x) for x in sys.argv[1].split('x')); feats = [32,64,128,256,320,320,320]
net = ResidualEncoderUNet(1, 7, feats, torch.nn.Conv3d, [3]*7, [1]+[2]*6, (1,3,4,6,6,6,6), 19,
    (1,)*6, conv_bias=True, norm_op=torch.nn.InstanceNorm3d, norm_op_kwargs={'eps':1e-5,'affine':True},
    nonlin=torch.nn.LeakyReLU, nonlin_kwargs={'inplace':True}, deep_supervision=True).cuda()
opt = torch.optim.SGD(net.parameters(), 1e-3, momentum=0.99, nesterov=True)
x = torch.randn(1,1,*ps, device='cuda')
w=np.array([1/2**i for i in range(6)]); w[-1]=0; w=w/w.sum()
lossf=DeepSupervisionWrapper(DC_and_CE_loss({'batch_dice':True,'smooth':1e-5,'do_bg':False,'ddp':False},{},weight_ce=1,weight_dice=1,ignore_label=None,dice_class=MemoryEfficientSoftDiceLoss),w)
ys=[torch.randint(0,19,(1,1,*[p//2**i for p in ps]),device='cuda').float() for i in range(6)]
for i in range(6):
    torch.cuda.synchronize(); t=time.time()
    with torch.autocast('cuda', dtype=torch.float16):
        out = net(x); loss = lossf(out, ys)
    loss.backward(); opt.step(); opt.zero_grad(set_to_none=True); torch.cuda.synchronize()
    print(f'iter {i}: {time.time()-t:.2f}s peak {torch.cuda.max_memory_allocated()/2**30:.1f} GiB', flush=True)
