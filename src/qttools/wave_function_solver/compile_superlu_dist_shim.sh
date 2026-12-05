
export SUPERLU_DIST_DIR="/capstor/store/cscs/pasc/c33/iterative_solver_investigation/petsc/arch-gh200-complex6"

mpicc -O2 -fPIC -shared qt_superlu_shim.c -o libqt_superlu_shim.so \
  -I$SUPERLU_DIST_DIR/include -L$SUPERLU_DIST_DIR/lib -lsuperlu_dist -Wl,-rpath,$SUPERLU_DIST_DIR/lib


export STRUMPACK_DIR="/capstor/store/cscs/pasc/c33/iterative_solver_investigation/petsc/arch-gh200-complex6"

export STRUMPACK_DIR=/ritom/scratch/cscs/amaeder/iwcn_width_scaling/STRUMPACK/install_debug
mpicc -O2 -fPIC -shared strumpack_shim.c -o libqt_strumpack_shim.so \
  -I$STRUMPACK_DIR/include -L$STRUMPACK_DIR/lib -L$STRUMPACK_DIR/lib64 -lstrumpack -Wl,-rpath,$STRUMPACK_DIR/lib -Wl,-rpath,$STRUMPACK_DIR/lib64


  
export STRUMPACK_DIR=/ritom/scratch/cscs/amaeder/iwcn_width_scaling/STRUMPACK/install
mpicc -O2 -fPIC -shared strumpack_shim.c -o libqt_strumpack_shim.so \
  -I$STRUMPACK_DIR/include -L$STRUMPACK_DIR/lib -L$STRUMPACK_DIR/lib64 -lstrumpack -Wl,-rpath,$STRUMPACK_DIR/lib -Wl,-rpath,$STRUMPACK_DIR/lib64

mpicc -O2 -fPIC -shared strumpack_shim.c -o libqt_strumpack_shim.so \
  -I$STRUMPACK_DIR/include -I$CUDA_HOME/include -I$CUDA_HOME/targets/sbsa-linux/include \
  -L$STRUMPACK_DIR/lib -L$STRUMPACK_DIR/lib64 -lstrumpack \
  -Wl,-rpath,$STRUMPACK_DIR/lib -Wl,-rpath,$STRUMPACK_DIR/lib64