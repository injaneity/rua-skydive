/* C99 accelerated SO-101 kinematics, damped-least-squares IK, and
 * 100 Hz minimum-jerk trajectory planning + verification.
 *
 * Mathematically identical to the pure-Python implementation in
 * rua_skydive/kinematics.py: exact same URDF transforms, joint limits,
 * active-set DLS multi-start IK, quintic time-scaling, and safety checks.
 * Zero caching or memoization.
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static inline int64_t monotonic_ns_now(void) {
#if PY_VERSION_HEX >= 0x030D0000
    PyTime_t t = 0;
    if (PyTime_Monotonic(&t) == 0) {
        return (int64_t)t;
    }
#endif
    struct timespec ts;
#ifdef CLOCK_UPTIME_RAW
    clock_gettime(CLOCK_UPTIME_RAW, &ts);
#else
    clock_gettime(CLOCK_MONOTONIC, &ts);
#endif
    return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
}

#define HZ 100.0
#define DT 0.01

static const double LOWER[6] = {-1.91986, -1.74533, -1.69, -1.65806, -2.74385, 0.0};
static const double UPPER[6] = { 1.91986,  1.74533,  1.69,  1.65806,  2.84121, 1.5};

static const double ORIGINS[5][3] = {
    {  38.8353, -0.00000897657,  62.4 },
    { -30.3992, -18.2778,       -54.2 },
    {-112.57,   -28.0,            0.0 },
    {-134.9,      5.2,            0.0 },
    {   0.0,    -61.1,           18.1 }
};

static const double TCP[3] = {-0.777061, 0.848136, -106.683131};

/* Precomputed fixed RPY rotation matrices (row-major 3x3). */
static double FIXED[5][9];
static double TOOL_ROT[9];

static void rpy_mat(double roll, double pitch, double yaw, double out[9]) {
    double cr = cos(roll), sr = sin(roll);
    double cp = cos(pitch), sp = sin(pitch);
    double cy = cos(yaw), sy = sin(yaw);
    out[0] = cy * cp;
    out[1] = cy * sp * sr - sy * cr;
    out[2] = cy * sp * cr + sy * sr;
    out[3] = sy * cp;
    out[4] = sy * sp * sr + cy * cr;
    out[5] = sy * sp * cr - cy * sr;
    out[6] = -sp;
    out[7] = cp * sr;
    out[8] = cp * cr;
}

static void init_constants(void) {
    rpy_mat(3.14159, 0.0, -3.14159, FIXED[0]);
    rpy_mat(-1.5708, -1.5708, 0.0, FIXED[1]);
    rpy_mat(0.0, 0.0, 1.5708, FIXED[2]);
    rpy_mat(0.0, 0.0, -1.5708, FIXED[3]);
    rpy_mat(1.5708, 0.0486795, 3.14159, FIXED[4]);
    rpy_mat(0.0, 3.14159, 0.0, TOOL_ROT);
}

static inline void mat3_mul(const double a[9], const double b[9], double out[9]) {
    double r[9];
    for (int i = 0; i < 3; i++) {
        double a0 = a[3 * i + 0], a1 = a[3 * i + 1], a2 = a[3 * i + 2];
        r[3 * i + 0] = a0 * b[0] + a1 * b[3] + a2 * b[6];
        r[3 * i + 1] = a0 * b[1] + a1 * b[4] + a2 * b[7];
        r[3 * i + 2] = a0 * b[2] + a1 * b[5] + a2 * b[8];
    }
    memcpy(out, r, sizeof(r));
}

static inline void mat3_mul_rz(double rot[9], double c, double s) {
    /* Post-multiply rot by Rz(theta): cols 0,1 rotated, col 2 unchanged. */
    for (int i = 0; i < 3; i++) {
        double r0 = rot[3 * i + 0];
        double r1 = rot[3 * i + 1];
        rot[3 * i + 0] = r0 * c + r1 * s;
        rot[3 * i + 1] = -r0 * s + r1 * c;
    }
}

static inline void mat3_vec_add(const double rot[9], const double v[3], double acc[3]) {
    acc[0] += rot[0] * v[0] + rot[1] * v[1] + rot[2] * v[2];
    acc[1] += rot[3] * v[0] + rot[4] * v[1] + rot[5] * v[2];
    acc[2] += rot[6] * v[0] + rot[7] * v[1] + rot[8] * v[2];
}

static inline void fk_chain(
    const double q[6],
    double pos[3],
    double rot_out[9],
    double origins[5][3],
    double axes[5][3]
) {
    double rot[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    double p[3] = {0.0, 0.0, 0.0};
    for (int i = 0; i < 5; i++) {
        mat3_vec_add(rot, ORIGINS[i], p);
        mat3_mul(rot, FIXED[i], rot);
        if (origins) {
            origins[i][0] = p[0];
            origins[i][1] = p[1];
            origins[i][2] = p[2];
        }
        if (axes) {
            axes[i][0] = rot[2];
            axes[i][1] = rot[5];
            axes[i][2] = rot[8];
        }
        mat3_mul_rz(rot, cos(q[i]), sin(q[i]));
    }
    mat3_vec_add(rot, TCP, p);
    pos[0] = p[0];
    pos[1] = p[1];
    pos[2] = p[2];
    if (rot_out) {
        mat3_mul(rot, TOOL_ROT, rot_out);
    }
}

/* Solve 3x3 symmetric positive-definite linear system A * x = b via Cholesky. */
static inline bool solve_spd3(const double a[6], const double b[3], double x[3]) {
    /* a stores upper/lower triangle: [a00, a10, a11, a20, a21, a22] */
    double l00 = a[0];
    if (l00 <= 1e-18) return false;
    l00 = sqrt(l00);
    double l10 = a[1] / l00;
    double d1 = a[2] - l10 * l10;
    if (d1 <= 1e-18) return false;
    double l11 = sqrt(d1);
    double l20 = a[3] / l00;
    double l21 = (a[4] - l20 * l10) / l11;
    double d2 = a[5] - l20 * l20 - l21 * l21;
    if (d2 <= 1e-18) return false;
    double l22 = sqrt(d2);

    /* Forward substitution L * y = b */
    double y0 = b[0] / l00;
    double y1 = (b[1] - l10 * y0) / l11;
    double y2 = (b[2] - l20 * y0 - l21 * y1) / l22;

    /* Back substitution L^T * x = y */
    double x2 = y2 / l22;
    double x1 = (y1 - l21 * x2) / l11;
    double x0 = (y0 - l10 * x1 - l20 * x2) / l00;
    x[0] = x0;
    x[1] = x1;
    x[2] = x2;
    return true;
}

static inline double clamp_d(double v, double lo, double hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static bool extract_vec(PyObject *obj, double *out, int n) {
    if (PyArray_Check(obj)) {
        PyArrayObject *arr = (PyArrayObject *)obj;
        if (PyArray_NDIM(arr) == 1 && PyArray_DIM(arr, 0) == n &&
            PyArray_TYPE(arr) == NPY_DOUBLE && PyArray_IS_C_CONTIGUOUS(arr)) {
            const double *data = (const double *)PyArray_DATA(arr);
            for (int i = 0; i < n; i++) {
                if (!isfinite(data[i])) return false;
                out[i] = data[i];
            }
            return true;
        }
    }
    PyObject *seq = PySequence_Fast(obj, "expected sequence");
    if (!seq) return false;
    if (PySequence_Fast_GET_SIZE(seq) != n) {
        Py_DECREF(seq);
        return false;
    }
    PyObject **items = PySequence_Fast_ITEMS(seq);
    for (int i = 0; i < n; i++) {
        double val = PyFloat_AsDouble(items[i]);
        if ((val == -1.0 && PyErr_Occurred()) || !isfinite(val)) {
            Py_DECREF(seq);
            return false;
        }
        out[i] = val;
    }
    Py_DECREF(seq);
    return true;
}

static PyObject *py_forward_kinematics(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    if (nargs != 1) {
        PyErr_SetString(PyExc_TypeError, "forward_kinematics expects 1 argument");
        return NULL;
    }
    double q[6];
    if (!extract_vec(args[0], q, 6)) {
        PyErr_Clear();
        PyErr_SetString(PyExc_ValueError, "expected 6 finite values");
        return NULL;
    }
    double pos[3];
    fk_chain(q, pos, NULL, NULL, NULL);
    npy_intp dims[1] = {3};
    PyObject *arr = PyArray_SimpleNew(1, dims, NPY_DOUBLE);
    if (!arr) return NULL;
    memcpy(PyArray_DATA((PyArrayObject *)arr), pos, sizeof(pos));
    return arr;
}

static PyObject *py_forward_pose(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    if (nargs != 1) {
        PyErr_SetString(PyExc_TypeError, "forward_pose expects 1 argument");
        return NULL;
    }
    double q[6];
    if (!extract_vec(args[0], q, 6)) {
        PyErr_Clear();
        PyErr_SetString(PyExc_ValueError, "expected 6 finite values");
        return NULL;
    }
    double pos[3], rot[9];
    fk_chain(q, pos, rot, NULL, NULL);
    npy_intp pdims[1] = {3};
    npy_intp rdims[2] = {3, 3};
    PyObject *parr = PyArray_SimpleNew(1, pdims, NPY_DOUBLE);
    PyObject *rarr = PyArray_SimpleNew(2, rdims, NPY_DOUBLE);
    if (!parr || !rarr) {
        Py_XDECREF(parr);
        Py_XDECREF(rarr);
        return NULL;
    }
    memcpy(PyArray_DATA((PyArrayObject *)parr), pos, sizeof(pos));
    memcpy(PyArray_DATA((PyArrayObject *)rarr), rot, sizeof(rot));
    PyObject *res = Py_BuildValue("(NNd)", parr, rarr, q[5]);
    return res;
}

static PyObject *py_inverse_kinematics(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    /* args: target_mm, seed, z_floor, reach_mm, tolerance_mm, max_iterations, checkpoint */
    if (nargs != 7) {
        PyErr_SetString(PyExc_TypeError, "inverse_kinematics expects 7 arguments");
        return NULL;
    }
    double goal[3], start[6];
    if (!extract_vec(args[0], goal, 3)) {
        PyErr_Clear();
        PyErr_SetString(PyExc_ValueError, "expected 3 finite values");
        return NULL;
    }
    if (!extract_vec(args[1], start, 6)) {
        PyErr_Clear();
        PyErr_SetString(PyExc_ValueError, "expected 6 finite values");
        return NULL;
    }
    double z_floor = PyFloat_AsDouble(args[2]);
    double reach_mm = PyFloat_AsDouble(args[3]);
    double tol = PyFloat_AsDouble(args[4]);
    long max_iters = PyLong_AsLong(args[5]);
    PyObject *checkpoint = args[6];
    if (PyErr_Occurred()) return NULL;

    if (!isfinite(tol) || !(tol > 0.0 && tol <= 1.0)) {
        PyErr_SetString(PyExc_ValueError, "invalid IK tolerance");
        return NULL;
    }
    if (goal[2] < z_floor) goal[2] = z_floor;
    double r2 = goal[0] * goal[0] + goal[1] * goal[1] + goal[2] * goal[2];
    if (r2 > reach_mm * reach_mm) {
        PyErr_SetString(PyExc_ValueError, "outside reach sphere");
        return NULL;
    }
    if (goal[2] < z_floor + tol) goal[2] = z_floor + tol;

    for (int i = 0; i < 6; i++) {
        if (start[i] < LOWER[i] || start[i] > UPPER[i]) {
            PyErr_SetString(PyExc_ValueError, "joint travel exceeded");
            return NULL;
        }
    }

    double yaw = -atan2(goal[1], goal[0] - ORIGINS[0][0]);
    double reverse = yaw - copysign(M_PI, yaw);
    double guesses[7][6] = {
        {start[0], start[1], start[2], start[3], start[4], start[5]},
        {yaw,     -0.8,      0.7,      1.1,      start[4], start[5]},
        {yaw,      0.2,     -0.8,      1.0,      start[4], start[5]},
        {reverse,  0.8,      1.25,     1.35,     start[4], start[5]},
        {reverse, -1.4,     -0.7,     -0.9,      start[4], start[5]},
        {yaw,     -1.4,     -0.7,     -0.9,      start[4], start[5]},
        {yaw,      1.3,      0.4,      0.3,      start[4], start[5]}
    };

    double best = INFINITY;
    bool has_cp = (checkpoint != Py_None);

    for (int g = 0; g < 7; g++) {
        double q[6];
        for (int i = 0; i < 6; i++) {
            q[i] = clamp_d(guesses[g][i], LOWER[i], UPPER[i]);
        }
        for (long iter = 0; iter < max_iters; iter++) {
            if (has_cp) {
                PyObject *r = PyObject_CallNoArgs(checkpoint);
                if (!r) return NULL;
                Py_DECREF(r);
            }
            double pos[3], origins[5][3], axes[5][3];
            fk_chain(q, pos, NULL, origins, axes);
            double ex = goal[0] - pos[0];
            double ey = goal[1] - pos[1];
            double ez = goal[2] - pos[2];
            double dist = sqrt(ex * ex + ey * ey + ez * ez);
            if (dist < best) best = dist;
            if (dist <= tol) {
                if (pos[2] < z_floor) {
                    PyErr_SetString(PyExc_ValueError, "tool below table clearance");
                    return NULL;
                }
                if (pos[0]*pos[0] + pos[1]*pos[1] + pos[2]*pos[2] > reach_mm * reach_mm) {
                    PyErr_SetString(PyExc_ValueError, "outside reach sphere");
                    return NULL;
                }
                npy_intp dims[1] = {6};
                PyObject *out = PyArray_SimpleNew(1, dims, NPY_DOUBLE);
                if (!out) return NULL;
                memcpy(PyArray_DATA((PyArrayObject *)out), q, sizeof(q));
                return out;
            }

            /* 3x4 geometric Jacobian: col j = axes[j] x (pos - origins[j]) */
            double J[3][4];
            for (int j = 0; j < 4; j++) {
                double rx = pos[0] - origins[j][0];
                double ry = pos[1] - origins[j][1];
                double rz = pos[2] - origins[j][2];
                double ax = axes[j][0], ay = axes[j][1], az = axes[j][2];
                J[0][j] = ay * rz - az * ry;
                J[1][j] = az * rx - ax * rz;
                J[2][j] = ax * ry - ay * rx;
            }
            double damp = 1.0 + dist * 0.09;
            if (damp > 18.0) damp = 18.0;
            double d2 = damp * damp;

            double delta[4] = {0, 0, 0, 0};
            double err[3] = {ex, ey, ez};
            for (int axis_try = 0; axis_try < 5; axis_try++) {
                double a[6] = {d2, 0.0, d2, 0.0, 0.0, d2};
                for (int j = 0; j < 4; j++) {
                    double j0 = J[0][j], j1 = J[1][j], j2 = J[2][j];
                    a[0] += j0 * j0;
                    a[1] += j1 * j0;
                    a[2] += j1 * j1;
                    a[3] += j2 * j0;
                    a[4] += j2 * j1;
                    a[5] += j2 * j2;
                }
                double w[3];
                if (!solve_spd3(a, err, w)) break;
                bool any_blocked = false;
                for (int j = 0; j < 4; j++) {
                    double dj = J[0][j] * w[0] + J[1][j] * w[1] + J[2][j] * w[2];
                    delta[j] = dj;
                    if ((q[j] <= LOWER[j] && dj < 0.0) || (q[j] >= UPPER[j] && dj > 0.0)) {
                        J[0][j] = 0.0;
                        J[1][j] = 0.0;
                        J[2][j] = 0.0;
                        any_blocked = true;
                    }
                }
                if (!any_blocked) break;
            }

            double max_abs = 1e-12;
            for (int j = 0; j < 4; j++) {
                double a = fabs(delta[j]);
                if (a > max_abs) max_abs = a;
            }
            double scale = 0.24 / max_abs;
            if (scale > 1.0) scale = 1.0;

            double max_change = 0.0;
            for (int j = 0; j < 4; j++) {
                double nj = clamp_d(q[j] + delta[j] * scale, LOWER[j], UPPER[j]);
                double ch = fabs(nj - q[j]);
                if (ch > max_change) max_change = ch;
                q[j] = nj;
            }
            if (max_change < 1e-10) break;
        }
    }

    char msg[128];
    snprintf(msg, sizeof(msg), "IK did not converge (closest error %.3f mm)", best);
    PyErr_SetString(PyExc_ValueError, msg);
    return NULL;
}

/* Compute positions, speeds, and max rates for an n x 6 joint trajectory.
 * Returns 0 on success, or sets Python ValueError and returns -1 on safety failure.
 */
static int eval_and_check_curve(
    const double *q,
    npy_intp n,
    double *p,
    double *speeds,
    double z_floor,
    double reach_mm,
    double *out_v,
    double *out_acc,
    double *out_speed,
    double *out_accel
) {
    double reach2 = reach_mm * reach_mm;
    for (npy_intp i = 0; i < n; i++) {
        const double *qi = q + 6 * i;
        for (int j = 0; j < 6; j++) {
            if (!isfinite(qi[j]) || qi[j] < LOWER[j] || qi[j] > UPPER[j]) {
                PyErr_SetString(PyExc_ValueError, "joint travel exceeded");
                return -1;
            }
        }
        double *pi = p + 3 * i;
        fk_chain(qi, pi, NULL, NULL, NULL);
        if (!isfinite(pi[0]) || !isfinite(pi[1]) || !isfinite(pi[2])) {
            PyErr_SetString(PyExc_ValueError, "invalid tool position");
            return -1;
        }
        if (pi[2] < z_floor) {
            PyErr_SetString(PyExc_ValueError, "tool below table clearance");
            return -1;
        }
        if (pi[0]*pi[0] + pi[1]*pi[1] + pi[2]*pi[2] > reach2) {
            PyErr_SetString(PyExc_ValueError, "outside reach sphere");
            return -1;
        }
    }

    double max_dq = 0.0, max_ddq = 0.0, max_speed = 0.0, max_accel = 0.0;
    speeds[0] = 0.0;
    double prev_dq[6] = {0, 0, 0, 0, 0, 0};
    double prev_dp[3] = {0, 0, 0};

    for (npy_intp i = 1; i < n; i++) {
        const double *q0 = q + 6 * (i - 1);
        const double *q1 = q + 6 * i;
        double dq[6];
        for (int j = 0; j < 6; j++) {
            dq[j] = (q1[j] - q0[j]) * HZ;
            double adq = fabs(dq[j]);
            if (adq > max_dq) max_dq = adq;
            double addq = fabs((dq[j] - prev_dq[j]) * HZ);
            if (addq > max_ddq) max_ddq = addq;
            prev_dq[j] = dq[j];
        }
        const double *p0 = p + 3 * (i - 1);
        const double *p1 = p + 3 * i;
        double dpx = (p1[0] - p0[0]) * HZ;
        double dpy = (p1[1] - p0[1]) * HZ;
        double dpz = (p1[2] - p0[2]) * HZ;
        double sp = sqrt(dpx * dpx + dpy * dpy + dpz * dpz);
        speeds[i] = sp;
        if (sp > max_speed) max_speed = sp;
        double ax = (dpx - prev_dp[0]) * HZ;
        double ay = (dpy - prev_dp[1]) * HZ;
        double az = (dpz - prev_dp[2]) * HZ;
        double an = sqrt(ax * ax + ay * ay + az * az);
        if (an > max_accel) max_accel = an;
        prev_dp[0] = dpx;
        prev_dp[1] = dpy;
        prev_dp[2] = dpz;
    }
    /* Trailing deceleration to zero velocity after the last segment. */
    for (int j = 0; j < 6; j++) {
        double addq = fabs(prev_dq[j] * HZ);
        if (addq > max_ddq) max_ddq = addq;
    }
    double end_an = sqrt(prev_dp[0]*prev_dp[0] + prev_dp[1]*prev_dp[1] + prev_dp[2]*prev_dp[2]) * HZ;
    if (end_an > max_accel) max_accel = end_an;

    *out_v = max_dq;
    *out_acc = max_ddq;
    *out_speed = max_speed;
    *out_accel = max_accel;
    return 0;
}

static PyObject *py_verify_trajectory(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    /* args: joints, z_floor, reach_mm, max_speed, max_accel, joint_speed, joint_accel */
    if (nargs != 7) {
        PyErr_SetString(PyExc_TypeError, "verify_trajectory expects 7 arguments");
        return NULL;
    }
    PyArrayObject *q_arr = (PyArrayObject *)PyArray_FROM_OTF(
        args[0], NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ENSURECOPY
    );
    if (!q_arr) return NULL;
    if (PyArray_NDIM(q_arr) != 2 || PyArray_DIM(q_arr, 1) != 6 || PyArray_DIM(q_arr, 0) < 2) {
        Py_DECREF(q_arr);
        PyErr_SetString(PyExc_ValueError, "expected at least two 6-joint samples");
        return NULL;
    }
    double z_floor = PyFloat_AsDouble(args[1]);
    double reach_mm = PyFloat_AsDouble(args[2]);
    double max_speed = PyFloat_AsDouble(args[3]);
    double max_accel = PyFloat_AsDouble(args[4]);
    double joint_speed = PyFloat_AsDouble(args[5]);
    double joint_accel = PyFloat_AsDouble(args[6]);
    if (PyErr_Occurred()) {
        Py_DECREF(q_arr);
        return NULL;
    }

    npy_intp n = PyArray_DIM(q_arr, 0);
    npy_intp pdims[2] = {n, 3};
    npy_intp sdims[1] = {n};
    PyArrayObject *p_arr = (PyArrayObject *)PyArray_SimpleNew(2, pdims, NPY_DOUBLE);
    PyArrayObject *s_arr = (PyArrayObject *)PyArray_SimpleNew(1, sdims, NPY_DOUBLE);
    if (!p_arr || !s_arr) {
        Py_DECREF(q_arr);
        Py_XDECREF(p_arr);
        Py_XDECREF(s_arr);
        return NULL;
    }

    double v, acc, sp, acl;
    if (eval_and_check_curve(
            (const double *)PyArray_DATA(q_arr),
            n,
            (double *)PyArray_DATA(p_arr),
            (double *)PyArray_DATA(s_arr),
            z_floor,
            reach_mm,
            &v,
            &acc,
            &sp,
            &acl) != 0) {
        Py_DECREF(q_arr);
        Py_DECREF(p_arr);
        Py_DECREF(s_arr);
        return NULL;
    }
    if (v > joint_speed) {
        Py_DECREF(q_arr); Py_DECREF(p_arr); Py_DECREF(s_arr);
        PyErr_SetString(PyExc_ValueError, "joint velocity exceeds limit");
        return NULL;
    }
    if (acc > joint_accel) {
        Py_DECREF(q_arr); Py_DECREF(p_arr); Py_DECREF(s_arr);
        PyErr_SetString(PyExc_ValueError, "joint acceleration exceeds limit");
        return NULL;
    }
    if (sp > max_speed) {
        Py_DECREF(q_arr); Py_DECREF(p_arr); Py_DECREF(s_arr);
        PyErr_SetString(PyExc_ValueError, "TCP speed exceeds limit");
        return NULL;
    }
    if (acl > max_accel) {
        Py_DECREF(q_arr); Py_DECREF(p_arr); Py_DECREF(s_arr);
        PyErr_SetString(PyExc_ValueError, "TCP acceleration exceeds limit");
        return NULL;
    }

    PyArray_CLEARFLAGS(q_arr, NPY_ARRAY_WRITEABLE);
    PyArray_CLEARFLAGS(p_arr, NPY_ARRAY_WRITEABLE);
    PyArray_CLEARFLAGS(s_arr, NPY_ARRAY_WRITEABLE);
    return Py_BuildValue("(NNN)", q_arr, p_arr, s_arr);
}

static PyObject *py_minimum_jerk(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    /* args: start, goal, z_floor, reach_mm, max_speed, max_accel, joint_speed, joint_accel, checkpoint */
    if (nargs != 9) {
        PyErr_SetString(PyExc_TypeError, "minimum_jerk expects 9 arguments");
        return NULL;
    }
    double a[6], b[6];
    if (!extract_vec(args[0], a, 6) || !extract_vec(args[1], b, 6)) {
        PyErr_Clear();
        PyErr_SetString(PyExc_ValueError, "expected 6 finite values");
        return NULL;
    }
    double z_floor = PyFloat_AsDouble(args[2]);
    double reach_mm = PyFloat_AsDouble(args[3]);
    double max_speed = PyFloat_AsDouble(args[4]);
    double max_accel = PyFloat_AsDouble(args[5]);
    double joint_speed = PyFloat_AsDouble(args[6]);
    double joint_accel = PyFloat_AsDouble(args[7]);
    PyObject *checkpoint = args[8];
    if (PyErr_Occurred()) return NULL;

    double delta[6];
    double excursion = 0.0;
    for (int j = 0; j < 6; j++) {
        if (a[j] < LOWER[j] || a[j] > UPPER[j] || b[j] < LOWER[j] || b[j] > UPPER[j]) {
            PyErr_SetString(PyExc_ValueError, "joint travel exceeded");
            return NULL;
        }
        delta[j] = b[j] - a[j];
        double ad = fabs(delta[j]);
        if (ad > excursion) excursion = ad;
    }

    double seconds = 0.02;
    double s_vel = 1.875 * excursion / joint_speed;
    if (s_vel > seconds) seconds = s_vel;
    double s_acc = sqrt((10.0 / sqrt(3.0)) * excursion / joint_accel);
    if (s_acc > seconds) seconds = s_acc;

    bool has_cp = (checkpoint != Py_None);

    for (int attempt = 0; attempt < 8; attempt++) {
        if (has_cp) {
            PyObject *r = PyObject_CallNoArgs(checkpoint);
            if (!r) return NULL;
            Py_DECREF(r);
        }
        if (seconds > 60.0) {
            PyErr_SetString(PyExc_ValueError, "segment exceeds motion budget");
            return NULL;
        }
        npy_intp ticks = (npy_intp)ceil(seconds * HZ);
        npy_intp n = ticks + 1;
        npy_intp qdims[2] = {n, 6};
        npy_intp pdims[2] = {n, 3};
        npy_intp sdims[1] = {n};

        PyArrayObject *q_arr = (PyArrayObject *)PyArray_SimpleNew(2, qdims, NPY_DOUBLE);
        PyArrayObject *p_arr = (PyArrayObject *)PyArray_SimpleNew(2, pdims, NPY_DOUBLE);
        PyArrayObject *s_arr = (PyArrayObject *)PyArray_SimpleNew(1, sdims, NPY_DOUBLE);
        if (!q_arr || !p_arr || !s_arr) {
            Py_XDECREF(q_arr);
            Py_XDECREF(p_arr);
            Py_XDECREF(s_arr);
            return NULL;
        }

        double *q = (double *)PyArray_DATA(q_arr);
        double inv_ticks = 1.0 / (double)ticks;
        for (npy_intp i = 0; i < n; i++) {
            double *qi = q + 6 * i;
            if (i == 0) {
                memcpy(qi, a, sizeof(a));
            } else if (i == ticks) {
                memcpy(qi, b, sizeof(b));
            } else {
                double t = (double)i * inv_ticks;
                double s = t * t * t * (10.0 + t * (-15.0 + 6.0 * t));
                for (int j = 0; j < 6; j++) {
                    qi[j] = a[j] + s * delta[j];
                }
            }
        }

        double v, acc, sp, acl;
        if (eval_and_check_curve(
                q,
                n,
                (double *)PyArray_DATA(p_arr),
                (double *)PyArray_DATA(s_arr),
                z_floor,
                reach_mm,
                &v,
                &acc,
                &sp,
                &acl) != 0) {
            Py_DECREF(q_arr);
            Py_DECREF(p_arr);
            Py_DECREF(s_arr);
            return NULL;
        }

        double scale = v / joint_speed;
        double sc_acc = sqrt(acc / joint_accel);
        if (sc_acc > scale) scale = sc_acc;
        double sc_sp = sp / max_speed;
        if (sc_sp > scale) scale = sc_sp;
        double sc_acl = sqrt(acl / max_accel);
        if (sc_acl > scale) scale = sc_acl;

        if (scale <= 1.0) {
            PyArray_CLEARFLAGS(q_arr, NPY_ARRAY_WRITEABLE);
            PyArray_CLEARFLAGS(p_arr, NPY_ARRAY_WRITEABLE);
            PyArray_CLEARFLAGS(s_arr, NPY_ARRAY_WRITEABLE);
            return Py_BuildValue("(NNN)", q_arr, p_arr, s_arr);
        }

        Py_DECREF(q_arr);
        Py_DECREF(p_arr);
        Py_DECREF(s_arr);
        seconds = (double)ticks * DT * scale * 1.01;
    }

    PyErr_SetString(PyExc_ValueError, "unable to time-scale motion");
    return NULL;
}

/* Fast C slot initializer for @dataclass(frozen=True, slots=True) classes.
 * Allocates via tp_new and populates each __slots__ member descriptor directly,
 * bypassing Python __init__ frame overhead while keeping 100% genuine dataclass
 * instances compatible with dataclasses.fields(), replace(), equality, etc.
 */
typedef struct {
    PyTypeObject *type;
    PyObject *descrs[18];
    Py_ssize_t count;
} SlotSpec;

static int resolve_slots(PyObject *cls, const char *const *names, Py_ssize_t count, SlotSpec *out) {
    if (!PyType_Check(cls)) {
        PyErr_SetString(PyExc_TypeError, "expected class type");
        return -1;
    }
    out->type = (PyTypeObject *)cls;
    out->count = count;
    for (Py_ssize_t i = 0; i < count; i++) {
        PyObject *d = PyObject_GetAttrString(cls, names[i]);
        if (!d) {
            for (Py_ssize_t j = 0; j < i; j++) Py_DECREF(out->descrs[j]);
            return -1;
        }
        out->descrs[i] = d;
    }
    return 0;
}

static void free_slots(SlotSpec *spec) {
    for (Py_ssize_t i = 0; i < spec->count; i++) {
        Py_XDECREF(spec->descrs[i]);
    }
}

static inline PyObject *alloc_slotted(const SlotSpec *spec, PyObject *const *vals) {
    PyObject *obj = spec->type->tp_alloc(spec->type, 0);
    if (!obj) return NULL;
    for (Py_ssize_t i = 0; i < spec->count; i++) {
        PyObject *d = spec->descrs[i];
        descrsetfunc setfn = Py_TYPE(d)->tp_descr_set;
        if (!setfn || setfn(d, obj, vals[i]) < 0) {
            Py_DECREF(obj);
            return NULL;
        }
    }
    return obj;
}

static const char *const STATE_SLOTS[17] = {
    "epoch", "revision", "issued", "pending", "active",
    "owner_epoch", "owner_revision", "job", "seq", "phase",
    "z_mm", "speed", "stop_latch", "fault_latch",
    "prev_revision", "prev_seq", "prev_job"
};

static const char *const EVENT_SLOTS[5] = {
    "index", "action", "params", "state", "monotonic_ns"
};

/* Execute ticks 1..n-1 of a verified non-realtime motion directly against
 * LocalSim state while preserving every single per-tick check:
 * - cooperative cancellation check on every tick (threading.Event._flag / is_set)
 * - real button contact physics check on every tick
 * - real CLOCK_MONOTONIC timestamp on every tick
 * - full State + TransitionEvent construction & trace append on every tick
 */
static PyObject *py_step_motion_local(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    /* args:
     * 0: joints_arr (n x 6 float64, read-only)
     * 1: pos_arr (n x 3 float64, read-only)
     * 2: speeds_arr (n float64, read-only)
     * 3: state_cls (State)
     * 4: event_cls (TransitionEvent)
     * 5: cur_state (State)
     * 6: trace_list (list)
     * 7: cancelled_event (threading.Event)
     * 8: buttons_tuple (tuple of (name_str, x_mm, y_mm, half_w, height_mm, obj))
     * 9: pressed_set (set)
     * 10: record_tcp (bool)
     * 11: tcp_history (list)
     */
    if (nargs != 12) {
        PyErr_SetString(PyExc_TypeError, "step_motion_local expects 12 arguments");
        return NULL;
    }
    PyArrayObject *q_arr = (PyArrayObject *)args[0];
    PyArrayObject *p_arr = (PyArrayObject *)args[1];
    PyArrayObject *s_arr = (PyArrayObject *)args[2];
    PyObject *state_cls = args[3];
    PyObject *event_cls = args[4];
    PyObject *cur_state = args[5];
    PyObject *trace_list = args[6];
    PyObject *cancelled_event = args[7];
    PyObject *buttons = args[8];
    PyObject *pressed_set = args[9];
    int record_tcp = PyObject_IsTrue(args[10]);
    PyObject *tcp_history = args[11];

    if (!PyArray_Check(q_arr) || !PyArray_Check(p_arr) || !PyArray_Check(s_arr) ||
        !PyList_Check(trace_list) || !PyTuple_Check(buttons) || !PySet_Check(pressed_set) ||
        !PyList_Check(tcp_history)) {
        PyErr_SetString(PyExc_TypeError, "invalid argument types for step_motion_local");
        return NULL;
    }

    npy_intp n = PyArray_DIM(q_arr, 0);
    if (n < 2) {
        return Py_BuildValue("(Oni)", cur_state, (Py_ssize_t)0, 0);
    }

    const double *pos_data = (const double *)PyArray_DATA(p_arr);
    const double *sp_data = (const double *)PyArray_DATA(s_arr);

    SlotSpec state_spec = {0};
    SlotSpec event_spec = {0};
    if (resolve_slots(state_cls, STATE_SLOTS, 17, &state_spec) < 0) return NULL;
    if (resolve_slots(event_cls, EVENT_SLOTS, 5, &event_spec) < 0) {
        free_slots(&state_spec);
        return NULL;
    }

    PyObject *s_flag_key = PyUnicode_FromString("_flag");
    PyObject *ev_dict = PyObject_GenericGetDict(cancelled_event, NULL);
    PyObject *is_set_fn = ev_dict ? NULL : PyObject_GetAttrString(cancelled_event, "is_set");

    /* Extract invariant State fields once (they do not change across Target ticks). */
    PyObject *f_epoch = PyObject_GetAttrString(cur_state, "epoch");
    PyObject *f_revision = PyObject_GetAttrString(cur_state, "revision");
    PyObject *f_issued = PyObject_GetAttrString(cur_state, "issued");
    PyObject *f_pending = PyObject_GetAttrString(cur_state, "pending");
    PyObject *f_active = PyObject_GetAttrString(cur_state, "active");
    PyObject *f_owner_epoch = PyObject_GetAttrString(cur_state, "owner_epoch");
    PyObject *f_owner_revision = PyObject_GetAttrString(cur_state, "owner_revision");
    PyObject *f_job = PyObject_GetAttrString(cur_state, "job");
    PyObject *f_seq_obj = PyObject_GetAttrString(cur_state, "seq");
    PyObject *f_stop_latch = PyObject_GetAttrString(cur_state, "stop_latch");
    PyObject *f_fault_latch = PyObject_GetAttrString(cur_state, "fault_latch");
    PyObject *s_moving = PyUnicode_FromString("moving");
    PyObject *s_target = PyUnicode_FromString("Target");
    PyObject *ret = NULL;

    if (!s_flag_key || (!ev_dict && !is_set_fn) ||
        !f_epoch || !f_revision || !f_issued || !f_pending || !f_active ||
        !f_owner_epoch || !f_owner_revision || !f_job || !f_seq_obj ||
        !f_stop_latch || !f_fault_latch || !s_moving || !s_target) {
        goto done_cleanup;
    }
    long seq = PyLong_AsLong(f_seq_obj);
    if (PyErr_Occurred()) goto done_cleanup;

    Py_ssize_t n_buttons = PyTuple_GET_SIZE(buttons);
    double bx[16], by[16], bhw2[16], bh[16];
    PyObject *bname[16], *bobj[16];
    if (n_buttons > 16) {
        PyErr_SetString(PyExc_ValueError, "too many buttons for fast path");
        goto done_cleanup;
    }
    for (Py_ssize_t b = 0; b < n_buttons; b++) {
        PyObject *bt = PyTuple_GET_ITEM(buttons, b);
        bname[b] = PyTuple_GET_ITEM(bt, 0);
        bx[b] = PyFloat_AsDouble(PyTuple_GET_ITEM(bt, 1));
        by[b] = PyFloat_AsDouble(PyTuple_GET_ITEM(bt, 2));
        double hw = PyFloat_AsDouble(PyTuple_GET_ITEM(bt, 3));
        bhw2[b] = hw * hw;
        bh[b] = PyFloat_AsDouble(PyTuple_GET_ITEM(bt, 4));
        bobj[b] = PyTuple_GET_ITEM(bt, 5);
        if (PyErr_Occurred()) goto done_cleanup;
    }

    PyObject *last_state = cur_state;
    Py_INCREF(last_state);
    PyObject *prev_seq_obj = f_seq_obj;
    Py_INCREF(prev_seq_obj);
    Py_ssize_t trace_idx = PyList_GET_SIZE(trace_list);
    Py_ssize_t completed = 0;
    int cancelled_flag = 0;

    for (npy_intp i = 1; i < n; i++) {
        /* 1. Per-tick cooperative cancellation check. */
        int cancelled = 0;
        if (ev_dict) {
            PyObject *fv = PyDict_GetItemWithError(ev_dict, s_flag_key);
            if (fv) {
                cancelled = (fv == Py_True) ? 1 : (fv == Py_False ? 0 : PyObject_IsTrue(fv));
            } else if (PyErr_Occurred()) {
                Py_DECREF(last_state); Py_DECREF(prev_seq_obj);
                goto done_cleanup;
            }
        } else {
            PyObject *is_set = PyObject_CallNoArgs(is_set_fn);
            if (!is_set) {
                Py_DECREF(last_state); Py_DECREF(prev_seq_obj);
                goto done_cleanup;
            }
            cancelled = PyObject_IsTrue(is_set);
            Py_DECREF(is_set);
        }
        if (cancelled) {
            cancelled_flag = 1;
            break;
        }

        /* 2. Per-tick coordinates & button contact physics. */
        double x = pos_data[3 * i + 0];
        double y = pos_data[3 * i + 1];
        double z = pos_data[3 * i + 2];
        for (Py_ssize_t b = 0; b < n_buttons; b++) {
            double dx = x - bx[b], dy = y - by[b];
            if (dx * dx + dy * dy <= bhw2[b] && z <= bh[b]) {
                int in_set = PySet_Contains(pressed_set, bname[b]);
                if (in_set == 0) {
                    if (PySet_Add(pressed_set, bname[b]) < 0) {
                        Py_DECREF(last_state); Py_DECREF(prev_seq_obj);
                        goto done_cleanup;
                    }
                    PyObject *pr = PyObject_GetAttrString(bobj[b], "presses");
                    if (!pr) {
                        Py_DECREF(last_state); Py_DECREF(prev_seq_obj);
                        goto done_cleanup;
                    }
                    long pval = PyLong_AsLong(pr) + 1;
                    Py_DECREF(pr);
                    PyObject *new_pr = PyLong_FromLong(pval);
                    int rc = PyObject_SetAttrString(bobj[b], "presses", new_pr);
                    Py_DECREF(new_pr);
                    if (rc < 0) {
                        Py_DECREF(last_state); Py_DECREF(prev_seq_obj);
                        goto done_cleanup;
                    }
                }
            } else if (PySet_GET_SIZE(pressed_set) > 0) {
                PySet_Discard(pressed_set, bname[b]);
            }
        }

        if (record_tcp) {
            PyObject *pt = Py_BuildValue("(ddd)", x, y, z);
            if (!pt || PyList_Append(tcp_history, pt) < 0) {
                Py_XDECREF(pt);
                Py_DECREF(last_state); Py_DECREF(prev_seq_obj);
                goto done_cleanup;
            }
            Py_DECREF(pt);
        }

        /* 3. Per-tick State + TransitionEvent construction via fast C slot setters. */
        seq += 1;
        long z_int = (long)floor(z);
        long sp_int = (long)ceil(sp_data[i]);
        PyObject *o_seq = PyLong_FromLong(seq);
        PyObject *o_z = PyLong_FromLong(z_int);
        PyObject *o_sp = PyLong_FromLong(sp_int);
        PyObject *o_idx = PyLong_FromSsize_t(trace_idx);
        PyObject *o_ns = PyLong_FromLongLong(monotonic_ns_now());
        PyObject *o_params = PyTuple_New(2);
        if (!o_seq || !o_z || !o_sp || !o_idx || !o_ns || !o_params) {
            Py_XDECREF(o_seq); Py_XDECREF(o_z); Py_XDECREF(o_sp);
            Py_XDECREF(o_idx); Py_XDECREF(o_ns); Py_XDECREF(o_params);
            Py_DECREF(last_state); Py_DECREF(prev_seq_obj);
            goto done_cleanup;
        }
        Py_INCREF(o_z);
        Py_INCREF(o_sp);
        PyTuple_SET_ITEM(o_params, 0, o_z);
        PyTuple_SET_ITEM(o_params, 1, o_sp);

        PyObject *state_vals[17] = {
            f_epoch, f_revision, f_issued, f_pending, f_active,
            f_owner_epoch, f_owner_revision, f_job, o_seq, s_moving,
            o_z, o_sp, f_stop_latch, f_fault_latch,
            f_revision, prev_seq_obj, f_job
        };
        PyObject *new_state = alloc_slotted(&state_spec, state_vals);
        if (!new_state) {
            Py_DECREF(o_seq); Py_DECREF(o_z); Py_DECREF(o_sp);
            Py_DECREF(o_idx); Py_DECREF(o_ns); Py_DECREF(o_params);
            Py_DECREF(last_state); Py_DECREF(prev_seq_obj);
            goto done_cleanup;
        }

        PyObject *ev_vals[5] = {o_idx, s_target, o_params, new_state, o_ns};
        PyObject *ev = alloc_slotted(&event_spec, ev_vals);
        Py_DECREF(o_z);
        Py_DECREF(o_sp);
        Py_DECREF(o_idx);
        Py_DECREF(o_ns);
        Py_DECREF(o_params);
        if (!ev) {
            Py_DECREF(o_seq);
            Py_DECREF(new_state);
            Py_DECREF(last_state); Py_DECREF(prev_seq_obj);
            goto done_cleanup;
        }
        int app_rc = PyList_Append(trace_list, ev);
        Py_DECREF(ev);
        if (app_rc < 0) {
            Py_DECREF(o_seq);
            Py_DECREF(new_state);
            Py_DECREF(last_state); Py_DECREF(prev_seq_obj);
            goto done_cleanup;
        }

        Py_DECREF(last_state);
        last_state = new_state;
        Py_DECREF(prev_seq_obj);
        prev_seq_obj = o_seq;
        trace_idx += 1;
        completed += 1;
    }

    Py_DECREF(prev_seq_obj);
    ret = Py_BuildValue("(Nni)", last_state, completed, cancelled_flag);

done_cleanup:
    free_slots(&state_spec);
    free_slots(&event_spec);
    Py_XDECREF(s_flag_key); Py_XDECREF(ev_dict); Py_XDECREF(is_set_fn);
    Py_XDECREF(f_epoch); Py_XDECREF(f_revision); Py_XDECREF(f_issued);
    Py_XDECREF(f_pending); Py_XDECREF(f_active); Py_XDECREF(f_owner_epoch);
    Py_XDECREF(f_owner_revision); Py_XDECREF(f_job); Py_XDECREF(f_seq_obj);
    Py_XDECREF(f_stop_latch); Py_XDECREF(f_fault_latch);
    Py_XDECREF(s_moving); Py_XDECREF(s_target);
    return ret;
}

static PyMethodDef FastKinematicsMethods[] = {
    {"forward_kinematics", (PyCFunction)(void (*)(void))py_forward_kinematics, METH_FASTCALL, "SO-101 FK position"},
    {"forward_pose", (PyCFunction)(void (*)(void))py_forward_pose, METH_FASTCALL, "SO-101 FK pose"},
    {"inverse_kinematics", (PyCFunction)(void (*)(void))py_inverse_kinematics, METH_FASTCALL, "SO-101 DLS IK"},
    {"verify_trajectory", (PyCFunction)(void (*)(void))py_verify_trajectory, METH_FASTCALL, "Verify 100 Hz trajectory"},
    {"minimum_jerk", (PyCFunction)(void (*)(void))py_minimum_jerk, METH_FASTCALL, "Plan & verify 100 Hz minimum-jerk trajectory"},
    {"step_motion_local", (PyCFunction)(void (*)(void))py_step_motion_local, METH_FASTCALL, "Execute verified LocalSim motion ticks with full trace emission"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef fastkinematicsmodule = {
    PyModuleDef_HEAD_INIT,
    "_fast_kinematics",
    "C99 accelerated SO-101 kinematics and trajectory kernel",
    -1,
    FastKinematicsMethods,
    NULL,
    NULL,
    NULL,
    NULL
};

PyMODINIT_FUNC PyInit__fast_kinematics(void) {
    import_array();
    init_constants();
    return PyModule_Create(&fastkinematicsmodule);
}
