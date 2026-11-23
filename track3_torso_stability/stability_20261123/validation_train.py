"""Blind validation training, same variant implementation plus its controls."""
import variant_train
variant_train.ARMS.update({'smooth_control':(0.,0.,0.),'smooth_pitch':(0.,0.,.1)})
if __name__=='__main__':variant_train.main()
