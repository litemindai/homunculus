for a in "x 1" "mlp 2" "attn 2" "heads 2" "dstate 2" "res 2" "mlp+attn+heads+dstate 2" "mlp+res 2"; do set -- $a; [ $1 = x ] && A="" || A=$1; node test.mjs "$A" $2 12; done
