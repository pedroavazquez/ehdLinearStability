// graded_injection_bump.geo
SetFactory("OpenCASCADE");

LX = 1.246;
LY = 1.0;

// Geometry points
Point(1) = {0, 0, 0};
Point(2) = {LX, 0, 0};
Point(3) = {LX, LY, 0};
Point(4) = {0, LY, 0};

Line(1) = {1, 2};      // bottom
Line(2) = {2, 3};      // right
Line(3) = {3, 4};      // top
Line(4) = {4, 1};      // left

cl1 = newreg;
Curve Loop(cl1) = {1, 2, 3, 4};
Plane Surface(1) = {cl1};

// Physical boundary tags
Physical Curve("Bottom") = {1};
Physical Curve("Right")  = {2};
Physical Curve("Top")    = {3};
Physical Curve("Left")   = {4};
Physical Surface("Domain") = {1};

// Structured mesh parameters (triangular)
hx = 0.02;       // target size along x
hy = 0.01;       // target size along y
bump_x = 0.2;    // clustering factor near left/right boundaries
bump_y = 0.2;    // clustering factor near bottom/top boundaries

nX = Max(1, Ceil(LX/hx));
nY = Max(1, Ceil(LY/hy));

Transfinite Line{1,3} = nX + 1 Using Bump bump_x;
Transfinite Line{2,4} = nY + 1 Using Bump bump_y;
Transfinite Surface{1};

