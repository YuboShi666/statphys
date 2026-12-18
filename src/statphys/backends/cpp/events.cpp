#include "streams.hpp"
#include <stdexcept>
#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace py = pybind11;
namespace {
using Size = py::ssize_t;
using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;

struct Edge {
    double threshold;
    Size to;
};

std::vector<std::vector<Edge>> compile_rows(const Array& rates) {
    if (rates.ndim()!=2 || rates.shape(0)!=rates.shape(1) || !rates.size())
        throw py::value_error("invalid rate matrix");
    const Size n = rates.shape(0);
    std::vector<std::vector<Edge>> rows(n);
    auto matrix = rates.unchecked<2>();
    for (Size i = 0; i < n; ++i) {
        double total = 0.;
        for (Size j = 0; j < n; ++j) {
            const double rate = matrix(i,j);
            if (rate == 0.) continue;
            if (i == j || !(rate>0.) || !std::isfinite(total+rate))
                throw py::value_error("invalid rate matrix");
            if (total+rate == total)
                throw py::value_error("rate ratio exceeds double precision");
            total += rate;
            rows[i].push_back({total, j});
        }
    }
    return rows;
}

Size choose(const std::vector<Edge>& row, double u) {
    auto edge = std::upper_bound(row.begin(), row.end(), u*row.back().threshold,
                    [](double v, const Edge& e){return v < e.threshold;});
    return (edge == row.end() ? row.back() : *edge).to;
}

py::tuple jumps(Array rates, Size state, double end, Size cap, uint64_t seed) {
    if (rates.ndim()!=2 || rates.shape(0)!=rates.shape(1) ||
        state<0 || state>=rates.shape(0) || !(end>0) || !std::isfinite(end) || cap<1)
        throw py::value_error("invalid continuous-time chain");
    const auto rows = compile_rows(rates);
    std::vector<double> times{0.};
    std::vector<int64_t> states{state};
    {
        py::gil_scoped_release release;
        std::mt19937_64 engine(seed);
        std::exponential_distribution<double> wait;
        std::uniform_real_distribution<double> uniform;
        double time = 0.;
        while (!rows[state].empty()) {
            const auto& row = rows[state];
            const double rate = row.back().threshold;
            const double next = time + wait(engine)/rate;
            if (next > end) break;
            if (next <= time) throw std::overflow_error("waiting time below clock resolution");
            if (times.size() > static_cast<size_t>(cap))
                throw std::runtime_error("max_events exceeded, no truncated path returned");
            state = choose(row,uniform(engine));
            time = next;
            times.push_back(time);
            states.push_back(state);
        }
    }
    Array t(times.size());
    py::array_t<int64_t> x(states.size());
    std::copy(times.begin(), times.end(), t.mutable_data());
    std::copy(states.begin(), states.end(), x.mutable_data());
    return py::make_tuple(t,x);
}

using Indices = py::array_t<int64_t, py::array::c_style | py::array::forcecast>;

// Keep sufficient statistics only. Each block has its own path-index offset.
py::tuple batch(Array rates, Indices starts, Array rewards, Array log_ratio,
                double end, Size cap, uint64_t seed, uint64_t offset) {
    const auto rows = compile_rows(rates);
    const Size n = rates.shape(0), p = starts.size();
    if (starts.ndim()!=1 || p<1 || !(end>0) || !std::isfinite(end) || cap<1 ||
        p>PY_SSIZE_T_MAX/8/n || rewards.ndim()!=2 || log_ratio.ndim()!=2 ||
        rewards.shape(0)!=n || rewards.shape(1)!=n ||
        log_ratio.shape(0)!=n || log_ratio.shape(1)!=n)
        throw py::value_error("invalid jump ensemble");
    Indices final(p), events(p);
    Array dwell({p,n}), total(p), logs(p);
    auto finish=final.mutable_data(), count=events.mutable_data();
    auto residence=dwell.mutable_data(), sum=total.mutable_data(), weight=logs.mutable_data();
    const auto initial=starts.data();
    const auto reward=rewards.data(), likelihood=log_ratio.data();
    {
        py::gil_scoped_release release;
        std::fill_n(residence,p*n,0.);
        for (Size k=0; k<p; ++k) {
            Size state=initial[k];
            if (state<0 || state>=n) throw std::invalid_argument("invalid initial state");
            std::mt19937_64 engine(streams::path_seed(seed,offset+k));
            std::exponential_distribution<double> wait;
            std::uniform_real_distribution<double> uniform;
            double t=0., value=0., logw=0.;
            Size jumps=0;
            double* time=residence+k*n;
            while (!rows[state].empty()) {
                const auto& row=rows[state];
                const double next=t+wait(engine)/row.back().threshold;
                if (next>end) break;
                if (next<=t) throw std::overflow_error("waiting time below clock resolution");
                if (jumps>=cap) throw std::runtime_error("max_events exceeded on one path");
                const Size dest=choose(row,uniform(engine));
                time[state]+=next-t;
                value+=reward[state*n+dest];
                logw+=likelihood[state*n+dest];
                state=dest;
                t=next;
                ++jumps;
            }
            time[state]+=end-t;
            finish[k]=state;
            count[k]=jumps;
            sum[k]=value;
            weight[k]=logw;
        }
    }
    return py::make_tuple(final,events,dwell,total,logs);
}

// Linear hazards b + A*x with integer displacements. Never clip a hazard.
py::tuple affine(Indices initial, Indices changes, Array bias, Array linear,
                 double end, Size cap, uint64_t seed) {
    const Size d=initial.size(), m=bias.size();
    if (initial.ndim()!=1 || !d || bias.ndim()!=1 || !m ||
        changes.ndim()!=2 || changes.shape(0)!=m || changes.shape(1)!=d ||
        linear.ndim()!=2 || linear.shape(0)!=m || linear.shape(1)!=d ||
        !(end>0) || !std::isfinite(end) || cap<1)
        throw py::value_error("invalid affine jump system");
    std::vector<int64_t> states(initial.data(),initial.data()+d), channels;
    std::vector<double> times{0.}, cdf(m);
    const auto step=changes.data();
    const auto a=linear.data(), b=bias.data();
    {
        py::gil_scoped_release release;
        std::mt19937_64 engine(seed);
        std::exponential_distribution<double> wait;
        std::uniform_real_distribution<double> uniform;
        while (times.back()<end) {
            const int64_t* x=states.data()+states.size()-d;
            double total=0.;
            for (Size j=0; j<m; ++j) {
                double rate=b[j];
                for (Size i=0; i<d; ++i) rate+=a[j*d+i]*x[i];
                if (!(rate>=0.) || !std::isfinite(total+rate))
                    throw std::invalid_argument("negative or nonfinite affine hazard");
                if (rate>0. && total+rate==total)
                    throw std::overflow_error("hazard range exceeds double precision");
                cdf[j]=(total+=rate);
            }
            if (total==0.) break;
            const double next=times.back()+wait(engine)/total;
            if (next>end) break;
            if (next<=times.back()) throw std::overflow_error("waiting time below clock resolution");
            if (channels.size()>=static_cast<size_t>(cap))
                throw std::runtime_error("max_events exceeded, path not returned");
            const double u=std::min(uniform(engine)*total,std::nextafter(total,0.));
            const Size j=std::upper_bound(cdf.begin(),cdf.end(),u)-cdf.begin();
            const size_t prev=states.size()-d;
            if (states.size()>static_cast<size_t>(PY_SSIZE_T_MAX/8-d))
                throw std::overflow_error("path too large");
            for (Size i=0; i<d; ++i) {
                const int64_t v=states[prev+i], delta=step[j*d+i];
                if ((delta>0 && v>INT64_MAX-delta) || (delta<0 && v<INT64_MIN-delta))
                    throw std::overflow_error("state outside int64 range");
                states.push_back(v+delta);
            }
            channels.push_back(j);
            times.push_back(next);
        }
    }
    Array t(times.size());
    Indices x({static_cast<Size>(times.size()),d}), j(channels.size());
    std::copy(times.begin(),times.end(),t.mutable_data());
    std::copy(states.begin(),states.end(),x.mutable_data());
    std::copy(channels.begin(),channels.end(),j.mutable_data());
    return py::make_tuple(t,x,j);
}

// Common exponential decay makes the superposed excitation a single clock.
// Compete a background exponential with the inverse integrated excess rate.
py::tuple hawkes(Array base, Array branching, Array initial, double beta,
                 double end, Size cap, uint64_t seed) {
    const Size n=base.size();
    if (base.ndim()!=1 || n<1 || initial.ndim()!=1 || initial.size()!=n ||
        branching.ndim()!=2 || branching.shape(0)!=n || branching.shape(1)!=n ||
        !(beta>0.) || !std::isfinite(beta) || !(end>0.) || !std::isfinite(end) || cap<1)
        throw py::value_error("invalid Hawkes parameters");
    const auto mu=base.data(), matrix=branching.data();
    std::vector<double> extra(initial.data(),initial.data()+n), cdf(n);
    double background=0.;
    for (Size i=0; i<n; ++i) {
        background+=mu[i];
        if (!(mu[i]>=0.) || !(extra[i]>=0.) || !std::isfinite(background+extra[i]))
            throw py::value_error("invalid initial intensity");
    }
    for (Size i=0; i<n*n; ++i)
        if (!(matrix[i]>=0.) || !std::isfinite(beta*matrix[i]))
            throw py::value_error("invalid excitation");
    std::vector<double> times, rates, hazards;
    std::vector<int64_t> marks;
    double t=0., tail=0.;
    {
        py::gil_scoped_release release;
        std::mt19937_64 engine(seed);
        std::exponential_distribution<double> wait;
        std::uniform_real_distribution<double> uniform;
        while (t<end) {
            double excess=0.;
            for (double x: extra) excess+=x;
            if (!std::isfinite(background+excess))
                throw std::overflow_error("nonfinite intensity");
            double dt=background ? wait(engine)/background : INFINITY;
            if (excess>0.) {
                const double u=wait(engine)*(beta/excess);
                if (u<1.) dt=std::min(dt,-std::log1p(-u)/beta);
            }
            const double interval=std::min(end-t,dt);
            const double integrated=background*interval+excess*(-std::expm1(-beta*interval)/beta);
            if (!std::isfinite(integrated)) throw std::overflow_error("nonfinite compensator");
            if (dt>end-t) {
                tail=integrated;
                break;
            }
            if (t+dt<=t) throw std::overflow_error("waiting time below clock resolution");
            if (times.size()>=static_cast<size_t>(cap))
                throw std::runtime_error("max_events exceeded, path not returned");
            const double decay=std::exp(-beta*dt);
            double total=0.;
            for (Size i=0; i<n; ++i) {
                extra[i]*=decay;
                const double rate=mu[i]+extra[i];
                if (rate>0. && total+rate==total)
                    throw std::overflow_error("intensity range exceeds double precision");
                cdf[i]=(total+=rate);
            }
            if (!(total>0.) || !std::isfinite(total))
                throw std::overflow_error("invalid intensity at event");
            const double u=std::min(uniform(engine)*total,std::nextafter(total,0.));
            const Size j=std::upper_bound(cdf.begin(),cdf.end(),u)-cdf.begin();
            t+=dt;
            times.push_back(t);
            marks.push_back(j);
            rates.push_back(mu[j]+extra[j]);
            hazards.push_back(integrated);
            for (Size i=0; i<n; ++i) extra[i]+=beta*matrix[i*n+j];
        }
    }
    Array time(times.size()), intensity(rates.size()), compensator(hazards.size());
    Indices types(marks.size());
    std::copy(times.begin(),times.end(),time.mutable_data());
    std::copy(marks.begin(),marks.end(),types.mutable_data());
    std::copy(rates.begin(),rates.end(),intensity.mutable_data());
    std::copy(hazards.begin(),hazards.end(),compensator.mutable_data());
    return py::make_tuple(time,types,intensity,compensator,tail);
}
} // namespace

void bind_events(py::module_& m) {
    m.def("jumps", &jumps);
    m.def("jump_batch", &batch);
    m.def("affine_jumps", &affine);
    m.def("hawkes", &hawkes);
}
