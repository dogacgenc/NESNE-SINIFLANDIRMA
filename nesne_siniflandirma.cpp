/*
 Caltech-101 - Nesne siniflandirma (C++17 / OpenCV 4)
 Derleme:
 g++ -O3 -std=c++17 nesne_siniflandirma.cpp -o nesne_siniflandirma $(pkg-config --cflags --libs opencv4)
 Calistirma:
 ./nesne_siniflandirma 101_ObjectCategories sonuclar
 Veri: https://data.caltech.edu/records/mzrjq-6wc02
 ZIP icindeki 101_ObjectCategories.tar.gz dosyasini da acin.
*/
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/ml.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <cctype>

using namespace std;
using namespace cv;
using namespace cv::ml;
namespace fs=std::filesystem;
constexpr int SEED=42, N=128, NC=5, RGB_D=48, LBP_D=256, HOG_D=8100;
const array<string,NC> CLASS={"airplanes","Motorbikes","watch","bonsai","butterfly"};
using FeatureVec=vector<double>;
struct Sample {fs::path path;int cls;string split;bool validation=false;};
struct Data {Mat X,y;vector<int> indices;};
struct Spec {string name;int kind,k=0;}; // 0: el KNN, 1: cv KNN, 2: linear, 3:RBF, 4:RTrees
const vector<Spec> SPECS={{"my_knn_1",0,1},{"my_knn_3",0,3},{"my_knn_5",0,5},
    {"cv_knn_1",1,1},{"cv_knn_3",1,3},{"cv_knn_5",1,5},
    {"svm_linear",2},{"svm_rbf",3},{"rtrees",4}};

// Onceki ROI odevindeki RGB, LBP, HOG: ayni boyut ve formul.
void l1(FeatureVec& v){double n=accumulate(v.begin(),v.end(),0.0);if(n>0)for(double& t:v)t/=n;}
void l2(FeatureVec& v){double n=sqrt(inner_product(v.begin(),v.end(),v.begin(),0.0));if(n>1e-12)for(double& t:v)t/=n;}

FeatureVec rgbHistogram(const Mat& rgb){
    FeatureVec v(RGB_D,0);
    for(int y=0;y<N;++y)for(int x=0;x<N;++x){
        Vec3b p=rgb.at<Vec3b>(y,x);
        for(int c=0;c<3;++c)++v[c*16+p[c]/16];
    }
    l1(v);return v;
}
FeatureVec gray(const Mat& rgb){
    FeatureVec g(N*N);
    for(int y=0;y<N;++y)for(int x=0;x<N;++x){
        Vec3b p=rgb.at<Vec3b>(y,x);
        g[y*N+x]=0.299*p[0]+0.587*p[1]+0.114*p[2];
    }
    return g;
}
FeatureVec lbpHistogram(const FeatureVec& g){
    const int dx[8]={-1,0,1,1,1,0,-1,-1},dy[8]={-1,-1,-1,0,1,1,1,0};
    FeatureVec h(LBP_D,0);
    for(int y=1;y<N-1;++y)for(int x=1;x<N-1;++x){
        int code=0;
        for(int k=0;k<8;++k)
            if(g[(y+dy[k])*N+x+dx[k]]>=g[y*N+x])code|=1<<k;
        ++h[code];
    }
    l1(h);return h;
}
FeatureVec hog(const FeatureVec& g){
    constexpr int CELL=8,BINS=9,C=N/CELL;
    constexpr double PI=3.14159265358979323846;
    FeatureVec hist(C*C*BINS,0), out;out.reserve(HOG_D);
    for(int y=1;y<N-1;++y)for(int x=1;x<N-1;++x){
        double gx=g[y*N+x+1]-g[y*N+x-1],gy=g[(y+1)*N+x]-g[(y-1)*N+x];
        double m=hypot(gx,gy),a=atan2(gy,gx)*180/PI;
        if(a<0)a+=180;
        if(a>=180)a-=180;
        double u=a*BINS/180.0;int j=int(floor(u));double f=u-j;
        int b=((y/CELL)*C+x/CELL)*BINS;
        hist[b+j%BINS]+=m*(1-f);
        hist[b+(j+1)%BINS]+=m*f;
    }
    for(int by=0;by<C-1;++by)for(int bx=0;bx<C-1;++bx){
        FeatureVec block;
        for(int dy=0;dy<2;++dy)for(int dx=0;dx<2;++dx){
            int p=((by+dy)*C+bx+dx)*BINS;
            block.insert(block.end(),hist.begin()+p,hist.begin()+p+BINS);
        }
        l2(block);for(double& v:block)v=min(v,0.2);l2(block);
        out.insert(out.end(),block.begin(),block.end());
    }
    return out;
}
array<FeatureVec,3> features(const fs::path& p){
    Mat im=imread(p.string(),IMREAD_COLOR);
    if(im.empty())throw runtime_error("Resim okunamadi: "+p.string());
    resize(im,im,Size(N,N),0,0,INTER_NEAREST);
    cvtColor(im,im,COLOR_BGR2RGB);
    FeatureVec g=gray(im);
    array<FeatureVec,3> result={rgbHistogram(im),lbpHistogram(g),hog(g)};
    for(FeatureVec& v:result)l2(v);
    return result;
}

// Sinif bazinda sabit seed ile siralama/karistirma/oranli bolme.
vector<Sample> splitData(const fs::path& root,const fs::path& out){
    mt19937 rng(SEED);vector<Sample> v;
    ofstream log(out/"split.csv");log<<"sinif,etiket,dosya,kume,ic_dogrulama\n";
    for(int c=0;c<NC;++c){
        fs::path d=root/CLASS[c];vector<fs::path> paths;
        if(!fs::is_directory(d))throw runtime_error("Sinif klasoru eksik: "+d.string());
        for(auto const& e:fs::directory_iterator(d)){
            if(!e.is_regular_file())continue;
            string ext=e.path().extension().string();
            transform(ext.begin(),ext.end(),ext.begin(),[](unsigned char x){return char(tolower(x));});
            if(ext==".jpg"||ext==".jpeg"||ext==".png"||ext==".bmp")paths.push_back(e.path());
        }
        sort(paths.begin(),paths.end());shuffle(paths.begin(),paths.end(),rng);
        if(paths.size()>100)paths.resize(100);
        int n=int(paths.size()),nt=int(lround(0.7*n)),nv=int(lround(0.2*nt));
        if(nt-nv<5||nv<1||n-nt<1)throw runtime_error("Yetersiz sinif ornegi");
        for(int i=0;i<n;++i){
            string sp=i<nt?"train":"test";bool val=i<nt&&i>=nt-nv;
            v.push_back({paths[i],c,sp,val});
            log<<CLASS[c]<<","<<c<<","<<paths[i].filename().string()<<","<<sp<<","<<int(val)<<"\n";
        }
        cout<<CLASS[c]<<": "<<n<<" secildi, "<<nt<<" train, "<<n-nt<<" test, "<<nv<<" ic dogrulama\n";
    }
    return v;
}
// mask 1=RGB, 2=LBP, 4=HOG; gruplar ayri L2 normlu; esit enerji.
Data matrixData(const vector<Sample>& v,const vector<array<FeatureVec,3>>& f,
                const vector<int>& ids,int mask){
    int dim=0,ng=0;const int dims[]={RGB_D,LBP_D,HOG_D};
    for(int j=0;j<3;++j)if(mask&(1<<j)){dim+=dims[j];++ng;}
    Data d{Mat(int(ids.size()),dim,CV_32F),Mat(int(ids.size()),1,CV_32S),ids};
    float weight=1.0f/sqrt(float(ng));
    for(int i=0;i<d.X.rows;++i){
        int idx=ids[i],k=0;float* p=d.X.ptr<float>(i);
        for(int j=0;j<3;++j)if(mask&(1<<j)){
            if(int(f[idx][j].size())!=dims[j])throw runtime_error("Ozellik boyutu hatasi");
            for(double t:f[idx][j])p[k++]=float(t)*weight;
        }
        d.y.at<int>(i)=v[idx].cls;
    }
    if(!checkRange(d.X))throw runtime_error("Gecersiz oznitelik");
    return d;
}
// Kendi KNN: onceki odevdeki Oklid uzakligi. Karekok siralamayi degistirmez.
// Esit oy varsa en kucuk sinif etiketi kazanir.
int ownKnn(const Mat& X,const Mat& y,const float* q,int k){
    vector<pair<double,int>> dist;dist.reserve(X.rows);
    for(int i=0;i<X.rows;++i){
        const float* p=X.ptr<float>(i);double d=0;
        for(int j=0;j<X.cols;++j){double delta=double(p[j])-q[j];d+=delta*delta;}
        dist.push_back({d,i});
    }
    partial_sort(dist.begin(),dist.begin()+k,dist.end());
    array<int,NC> vote{};
    for(int i=0;i<k;++i)++vote[y.at<int>(dist[i].second)];
    return int(max_element(vote.begin(),vote.end())-vote.begin());
}
struct Model {Spec spec;Mat X,y;Ptr<StatModel> ptr;double C=0,gamma=0;};
Model fit(const Spec& s,const Data& d){
    setRNGSeed(SEED);Model m{s,{}, {},{},0,0};
    if(s.kind==0){m.X=d.X;m.y=d.y;return m;}
    if(s.kind==1){
        auto p=KNearest::create();p->setIsClassifier(true);
        p->setAlgorithmType(KNearest::BRUTE_FORCE);p->setDefaultK(s.k);
        if(!p->train(d.X,ROW_SAMPLE,d.y))throw runtime_error("KNearest egitimi basarisiz");
        m.ptr=p;
    }else if(s.kind==2||s.kind==3){
        auto p=SVM::create();p->setType(SVM::C_SVC);
        p->setKernel(s.kind==2?SVM::LINEAR:SVM::RBF);
        p->setTermCriteria(TermCriteria(TermCriteria::MAX_ITER+TermCriteria::EPS,2000,1e-5));
        // Arama yalniz egitim verisi icinde 3 katli CV.
        ParamGrid Cgrid(0.1,100.1,10);
        ParamGrid Ggrid=s.kind==3?ParamGrid(0.1,10.1,10):ParamGrid(0,0,0);
        ParamGrid off(0,0,0);
        auto td=TrainData::create(d.X,ROW_SAMPLE,d.y);
        if(!p->trainAuto(td,3,Cgrid,Ggrid,off,off,off,off,false))throw runtime_error("SVM trainAuto basarisiz");
        m.C=p->getC();m.gamma=s.kind==3?p->getGamma():0;m.ptr=p;
    }else{
        auto p=RTrees::create();
        p->setMaxDepth(12);p->setMinSampleCount(2);p->setMaxCategories(NC);
        p->setActiveVarCount(0);p->setCalculateVarImportance(false);
        p->setTermCriteria(TermCriteria(TermCriteria::MAX_ITER,100,0));
        if(!p->train(d.X,ROW_SAMPLE,d.y))throw runtime_error("RTrees egitimi basarisiz");
        m.ptr=p;
    }
    return m;
}
vector<int> predict(const Model& m,const Data& d){
    vector<int> v;v.reserve(d.X.rows);
    if(m.spec.kind==0){
        for(int i=0;i<d.X.rows;++i)v.push_back(ownKnn(m.X,m.y,d.X.ptr<float>(i),m.spec.k));
    }else{
        Mat result;
        // KNearest::predict, kaydedilmis defaultK ile findNearest kullanir.
        m.ptr->predict(d.X,result);
        for(int i=0;i<d.X.rows;++i)v.push_back(int(lround(result.at<float>(i))));
    }
    for(int p:v)if(p<0||p>=NC)throw runtime_error("Tahmin etiketi gecersiz");
    return v;
}
Model reload(const Model& m,const fs::path& file){
    Model r{m.spec,{}, {},{},m.C,m.gamma};
    if(m.spec.kind==0){
        {FileStorage f(file.string(),FileStorage::WRITE);if(!f.isOpened())throw runtime_error("Model yazilamadi");
         f<<"samples"<<m.X<<"labels"<<m.y<<"k"<<m.spec.k;}
        FileStorage f(file.string(),FileStorage::READ);if(!f.isOpened())throw runtime_error("Model okunamadi");
        f["samples"]>>r.X;f["labels"]>>r.y;f["k"]>>r.spec.k;
        if(r.X.empty()||r.y.empty())throw runtime_error("KNN dosyasi bos");
    }else{
        m.ptr->save(file.string());
        if(m.spec.kind==1)r.ptr=Algorithm::load<KNearest>(file.string());
        else if(m.spec.kind==2||m.spec.kind==3)r.ptr=Algorithm::load<SVM>(file.string());
        else r.ptr=Algorithm::load<RTrees>(file.string());
        if(r.ptr.empty()||!r.ptr->isTrained())throw runtime_error("Model yuklenemedi");
    }
    return r;
}
struct Result{int correct=0;array<array<int,NC>,NC> cm{};double acc=0;};
Result evaluate(const Data& d,const vector<int>& p){
    Result r;if(int(p.size())!=d.y.rows)throw runtime_error("Tahmin boyutu hatali");
    for(int i=0;i<d.y.rows;++i){int t=d.y.at<int>(i);++r.cm[t][p[i]];r.correct+=t==p[i];}
    r.acc=100.0*r.correct/d.y.rows;return r;
}
void saveCM(const fs::path& out,const string& name,const Result& r){
    ofstream f(out/("cm_"+name+".csv"));f<<"gercek/tahmin";for(auto c:CLASS)f<<","<<c;f<<"\n";
    for(int i=0;i<NC;++i){f<<CLASS[i];for(int j=0;j<NC;++j)f<<","<<r.cm[i][j];f<<"\n";}
}
void preds(ofstream& f,const string& name,const vector<Sample>& all,const Data& d,const vector<int>& p){
    for(int i=0;i<d.y.rows;++i){
        const Sample& s=all[d.indices[i]];
        f<<name<<","<<CLASS[s.cls]<<","<<CLASS[p[i]]<<","<<s.path.filename().string()<<"\n";
    }
}
int main(int argc,char** argv){
    try{
        if(argc<2||argc>3){cerr<<"Kullanim: "<<argv[0]<<" 101_ObjectCategories [sonuclar]\n";return 1;}
        setNumThreads(1);setRNGSeed(SEED);
        fs::path root=argv[1],out=argc==3?argv[2]:"sonuclar";
        fs::create_directories(out/"models");
        auto samples=splitData(root,out);
        vector<array<FeatureVec,3>> feat;vector<int> train,test,core,val;
        for(int i=0;i<int(samples.size());++i){
            auto& s=samples[i];
            // Her resim bagimsiz islenir; test verisinden parametre ogrenilmez.
            feat.push_back(features(s.path));
            if(s.split=="test")test.push_back(i);else{train.push_back(i);(s.validation?val:core).push_back(i);}
        }
        Data dc=matrixData(samples,feat,core,7),dv=matrixData(samples,feat,val,7);
        cout<<"Model secimi: "<<dc.X.rows<<" ic egitim, "<<dv.X.rows<<" ic dogrulama\n"<<flush;
        ofstream vfile(out/"validation.csv");vfile<<"model,dogru,toplam,dogruluk,C,gamma\n";
        vfile<<setprecision(10);
        double best=-1;Spec winner=SPECS.front();
        for(const auto& s:SPECS){
            cout<<"Dogrulama "<<s.name<<flush;
            auto m=fit(s,dc);auto pred=predict(m,dv);auto r=evaluate(dv,pred);
            vfile<<s.name<<","<<r.correct<<","<<dv.X.rows<<","<<r.acc<<","<<m.C<<","<<m.gamma<<"\n";
            cout<<" -> "<<r.acc<<"%\n"<<flush;
            // Esitlikte listede ilk model; test kullanilmaz.
            if(r.acc>best+1e-9){best=r.acc;winner=s;}
        }
        vfile.close();cout<<"Secilen model: "<<winner.name<<"\n"<<flush;
        ofstream bestf(out/"selected.txt");bestf<<winner.name<<"\n";bestf.close();

        Data tr=matrixData(samples,feat,train,7),te=matrixData(samples,feat,test,7);
        cout<<"Train "<<tr.X.rows<<"x"<<tr.X.cols<<" CV_32F; test "<<te.X.rows<<"x"<<te.X.cols<<"; etiket CV_32S\n";
        ofstream results(out/"results.csv"),pfile(out/"predictions.csv");
        results<<"model,oznitelik,egitim,test,dogru,dogruluk,C,gamma\n"<<setprecision(10);
        pfile<<"model,gercek,tahmin,dosya\n";
        auto run=[&](const Spec& s,const Data& a,const Data& b,const string& group,const string& name){
            cout<<"Tam egitim "<<name<<flush;
            Model m=fit(s,a);Model saved=reload(m,out/"models"/(name+".yml.gz"));
            vector<int> p=predict(saved,b);Result r=evaluate(b,p);
            // Model dosyasi ayni tahmini vermeli.
            if(p!=predict(m,b))throw runtime_error("Kaydet/yukle tahmin farki: "+name);
            results<<s.name<<","<<group<<","<<a.X.rows<<","<<b.X.rows<<","<<r.correct<<","<<r.acc<<","<<m.C<<","<<m.gamma<<"\n";
            results.flush();preds(pfile,name,samples,b,p);pfile.flush();saveCM(out,name,r);
            // Temel modellerde yanlis tahmin edilen resimleri ayrica kaydet.
            if(group=="all"){
                fs::path err=out/"hatalar"/name;fs::create_directories(err);
                for(int i=0;i<b.y.rows;++i)if(p[i]!=b.y.at<int>(i)){
                    const Sample& x=samples[b.indices[i]];
                    fs::copy_file(x.path,err/(CLASS[x.cls]+"__"+CLASS[p[i]]+"__"+x.path.filename().string()),
                                  fs::copy_options::overwrite_existing);
                }
            }
            cout<<" -> "<<r.correct<<"/"<<b.X.rows<<" ("<<r.acc<<"%)\n"<<flush;
        };
        for(auto s:SPECS)run(s,tr,te,"all",s.name);
        // Tum adaylara ayni ablasyon planini uygula. Test siralamasi egitimi etkilemez.
        const vector<pair<int,string>> groups={{1,"rgb"},{2,"lbp"},{4,"hog"}};
        for(auto [mask,group]:groups){
            Data a=matrixData(samples,feat,train,mask),b=matrixData(samples,feat,test,mask);
            for(const auto& s:SPECS)run(s,a,b,group,s.name+"_"+group);
        }
        cout<<"Tamamlandi: "<<out.string()<<"\n";
    }catch(const exception& e){cerr<<"Hata: "<<e.what()<<"\n";return 1;}
}
