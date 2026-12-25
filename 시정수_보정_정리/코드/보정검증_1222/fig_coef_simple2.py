"""간단 버전에 식의 분자와 분모 뜻을 적은 것. 나머지는 fig_coef_simple.py와 같다."""
import fig_coef_simple as m,sys; m.LAB=True; build=m.build
if __name__=='__main__':
    out=sys.argv[1]; d=int(sys.argv[2]); fig,_,_=build(); fig.savefig(out+'.png',dpi=d)
    if d>=600: fig.savefig(out+'.pdf',dpi=600)
