mkdir -p data && cd data
B="https://ssd-api.jpl.nasa.gov/periodic_orbits.api?sys=earth-moon"
get(){ curl -s -m 60 "$B&$1" -o "$2.json"; }
for L in 1 2 3; do get "family=lyapunov&libr=$L" lyap_L$L; for br in N S; do get "family=halo&libr=$L&branch=$br" halo_L${L}_$br; done; get "family=vertical&libr=$L" vert_L$L; get "family=axial&libr=$L" axial_L$L; done
for L in 4 5; do get "family=longp&libr=$L" longp_L$L; get "family=short&libr=$L" short_L$L; get "family=vertical&libr=$L" vert_L$L; get "family=axial&libr=$L" axial_L$L; done
for br in N S; do get "family=butterfly&branch=$br" butterfly_$br; get "family=dragonfly&branch=$br" dragonfly_$br; done
get "family=dro" dro; get "family=dpo" dpo
for br in E W; do get "family=lpo&branch=$br" lpo_$br; done
for pq in 11 12 13 14 21 23 31 32 34 41 43; do get "family=resonant&branch=$pq" res_$pq; done
