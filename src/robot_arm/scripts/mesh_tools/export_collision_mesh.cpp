// Copyright 2026 xiami
// SPDX-License-Identifier: Apache-2.0

#include <geometric_shapes/mesh_operations.h>
#include <fstream>
#include <iostream>
#include <cstdint>
int main(int argc,char**argv){
 if(argc!=4)return 2;
 auto *m=shapes::createMeshFromResource(argv[1]);if(!m)return 3;
 double scale=std::stod(argv[3]);
 std::ofstream out(argv[2],std::ios::binary);
 char header[80]={};out.write(header,80);
 uint32_t n=m->triangle_count;out.write(reinterpret_cast<char*>(&n),4);
 for(unsigned i=0;i<n;++i){
  float values[12]={};
  for(int v=0;v<3;++v)for(int j=0;j<3;++j)values[3+v*3+j]=m->vertices[3*m->triangles[3*i+v]+j]*scale;
  out.write(reinterpret_cast<char*>(values),48);uint16_t attribute=0;out.write(reinterpret_cast<char*>(&attribute),2);
 }
 delete m;return out.good()?0:4;
}
