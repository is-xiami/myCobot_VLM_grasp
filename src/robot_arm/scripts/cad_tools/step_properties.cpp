// Copyright 2026 xiami
// SPDX-License-Identifier: Apache-2.0
#include <STEPControl_Reader.hxx>
#include <BRepPrimAPI_MakeBox.hxx>
#include <cmath>
#include <string>
#include <BRepGProp.hxx>
#include <GProp_GProps.hxx>
#include <BRepCheck_Analyzer.hxx>
#include <BRepBndLib.hxx>
#include <Bnd_Box.hxx>
#include <TopExp.hxx>
#include <TopoDS.hxx>
#include <TopTools_IndexedMapOfShape.hxx>
#include <Interface_Static.hxx>
#include <fstream>
#include <iomanip>
#include <iostream>

int main(int argc, char** argv)
{
  if (argc == 2 && std::string(argv[1]) == "--self-test")
  {
    GProp_GProps properties;
    BRepGProp::VolumeProperties(BRepPrimAPI_MakeBox(10.0, 10.0, 10.0).Shape(), properties, true);
    const double per_kg = properties.MatrixOfInertia().Value(1,1) / properties.Mass() * 1e-6;
    const bool valid = std::abs(properties.Mass() * 1e-9 - 1e-6) < 1e-14 &&
                       std::abs(per_kg - 1.0/60000.0) < 1e-12 &&
                       std::abs(properties.CentreOfMass().X()*1e-3 - 0.005) < 1e-12;
    std::cout << "10 mm cube SI volume, COM and inertia: " << (valid ? "PASS" : "FAIL") << std::endl;
    return valid ? 0 : 5;
  }
  if (argc != 3) return 2;
  Interface_Static::SetCVal("xstep.cascade.unit", "MM");
  STEPControl_Reader reader;
  if (reader.ReadFile(argv[1]) != IFSelect_RetDone) return 3;
  reader.SetSystemLengthUnit(1.0);  // OCCT system unit: one millimeter.
  reader.TransferRoots();
  TopTools_IndexedMapOfShape solids;
  TopExp::MapShapes(reader.OneShape(), TopAbs_SOLID, solids);
  std::ofstream out(argv[2]);
  out << std::setprecision(16) << "{\n  \"method\": \"OCCT closed-solid volume integration; uniform unit mass\",\n  \"solids\": [\n";
  for (int i = 1; i <= solids.Extent(); ++i)
  {
    const TopoDS_Shape& shape = solids(i);
    GProp_GProps properties;
    BRepGProp::VolumeProperties(shape, properties, true);
    const double volume = properties.Mass();
    const gp_Pnt center = properties.CentreOfMass();
    const gp_Mat inertia = properties.MatrixOfInertia();
    Bnd_Box box;
    BRepBndLib::Add(shape, box);
    double x0,y0,z0,x1,y1,z1;
    box.Get(x0,y0,z0,x1,y1,z1);
    if (i > 1) out << ",\n";
    out << "    {\"index\":" << i << ",\"valid_brep\":"
        << (BRepCheck_Analyzer(shape).IsValid() ? "true" : "false")
        << ",\"volume_m3\":" << volume * 1e-9
        << ",\"com_cad_m\":[" << center.X()*1e-3 << "," << center.Y()*1e-3 << "," << center.Z()*1e-3
        << "],\"bounds_cad_m\":[[" << x0*1e-3 << "," << y0*1e-3 << "," << z0*1e-3 << "],["
        << x1*1e-3 << "," << y1*1e-3 << "," << z1*1e-3 << "]],\"inertia_per_kg_cad_axes_m2\":[";
    for (int row = 1; row <= 3; ++row)
    {
      if (row > 1) out << ",";
      out << "[";
      for (int col = 1; col <= 3; ++col)
      {
        if (col > 1) out << ",";
        out << (volume > 0 ? inertia.Value(row,col)/volume*1e-6 : 0);
      }
      out << "]";
    }
    out << "]}";
  }
  out << "\n  ]\n}\n";
  return out.good() ? 0 : 4;
}
